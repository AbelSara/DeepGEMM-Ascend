import math
from contextlib import nullcontext

import torch
import torch.distributed as dist

from .. import _C

BLOCK_N = _C._mega_moe_block_n


def _mma_formats(mma_type: str) -> tuple[bool, bool]:
    """Native FP4 MMA selection for Linear1 and Linear2, respectively."""
    if mma_type in ('fp8xfp4', 'fp8xfp4+fp8xfp4', 'fp8xfp8+fp8xfp8'):
        return False, False
    if mma_type in ('fp4xfp4+fp8xfp4', 'fp4xfp4+fp4xfp4'):
        return True, mma_type == 'fp4xfp4+fp4xfp4'
    raise ValueError(f'Unsupported MegaMoE mma_type: {mma_type}')


class SymmBuffer:
    """Shared storage for MegaMoE UBMEM pull/push.

    mma_type selects routed Linear1 + Linear2. The default fp8xfp4 aliases
    fp8xfp4+fp8xfp4. The fp4xfp4+fp8xfp4 and fp4xfp4+fp4xfp4 modes
    take packed FP4 x and, by default, packed FP4 weights for all experts.
    With shared_w8a8=True, supply FP8 weights for both shared layers and write
    local E4M3 input and packed UE8M0 scales to shared_l1_acts and
    shared_l1_acts_sf before each call. Routed x and x_sf still take packed FP4.
    prepare_fp4_fp8_inputs can populate both input views from BF16.
    prepare_w4_inputs also copies the selected expert IDs and probabilities.
    Use the same mma_type in transform_weights_for_mega_moe.

    fp8xfp8+fp8xfp8 takes routed E4M3 weights and E4M3 inputs for both layers.
    The M2 projected layer uses one shared expert and defaults to SiTUGLU.
    Other buffer configurations default to SwiGLU.

    Routed input, intermediate and output buffers use separate rings with the same block capacity

    Each topk_idx entry is an expert in [0, num_experts) or -1 for an ignored route.
    Ignored routes do not contribute, regardless of their topk_weights value.
    Shape and capacity attributes describe the C++ layout and must not be modified.
    Registered allocations stay in the pool until process exit; destroy() does not free HBM.
    Allocation order and buffer/handle owner lifetimes must match across ranks.
    Use base to share one allocation across sequential configurations.
    Data views borrow memory: keep a SymmBuffer owner alive until all accesses complete.
    Views become invalid when the last owner releases its lease, even if the views are retained
    """

    def __init__(self, group: dist.ProcessGroup,
                 num_experts: int,
                 num_max_tokens_per_rank: int, num_topk: int,
                 hidden: int, intermediate_hidden: int,
                 num_shared_experts: int = 0,
                 mma_type: str = 'fp8xfp4',
                 activation: str | None = None,
                 base: 'SymmBuffer | None' = None, *, shared_w8a8: bool = False, m2_projected: bool = False):
        self.linear1_fp4, self.linear2_fp4 = _mma_formats(mma_type)
        if activation is None:
            activation = 'situglu' if m2_projected else 'swiglu'
        if activation not in ('situglu', 'swiglu'):
            raise ValueError(f'Unsupported activation: {activation}')
        self.group = group
        self.num_experts = num_experts
        self.num_max_tokens_per_rank = num_max_tokens_per_rank
        self.num_topk = num_topk
        self.hidden = hidden
        self.intermediate_hidden = intermediate_hidden
        self.num_shared_experts = num_shared_experts
        self.mma_type = mma_type
        self.shared_w8a8 = shared_w8a8
        self.m2_projected = m2_projected
        self.activation = activation

        num_bytes, slice_input_buffers = _C.get_symm_buffer_size_for_mega_moe(
            group.size(), num_experts, num_max_tokens_per_rank, num_topk,
            hidden, intermediate_hidden, mma_type, activation, num_shared_experts, shared_w8a8, m2_projected)
        if base is None:
            rank_idx = group.rank()
            self.handle = _C.SymmBuffer(rank_idx, group.size(),
                                        group._get_backend(torch.device('npu')).get_hccl_comm_name(rank_idx), num_bytes)
            self.buffer = self.handle.buffer
            torch.npu.synchronize()
            dist.barrier(group)
        else:
            assert base.buffer is not None and base.handle is not None and base.group is group, 'Cannot reuse an invalid symmetric buffer'
            assert num_bytes <= base.buffer.nbytes, f'Requires {num_bytes} bytes, but the base buffer has {base.buffer.nbytes}'
            # Shared scratch must be used in order, with inputs refilled for each layout
            self.buffer = base.buffer
            self.handle = base.handle

        (self.x, self.x_sf, self.topk_idx, self.topk_weights,
         self.shared_l1_acts, self.shared_l1_acts_sf, self.shared_l2_acts, self.shared_l2_acts_sf,
         self.l1_acts, self.l1_acts_sf, self.l2_acts, self.l2_acts_sf,
         self._expert_recv_count) = slice_input_buffers(self.handle)

    def prepare_fp4_fp8_inputs(self, x: torch.Tensor, *, fp4_scale_alg: int = 0, fp8_scale_alg: int = 1) -> None:
        """Quantize local BF16 tokens into routed FP4 and shared FP8 storage on the current stream.

        Uses CANN DynamicMxQuantV3 with 32-element groups, rint rounding and native
        scale algorithms. Select the algorithms used by the model's input quantizer.
        The caller supplies top-k indices and weights before running MegaMoE.
        """
        if self.handle is None or not (self.linear1_fp4 and self.shared_w8a8 and self.num_shared_experts):
            raise ValueError("expected a live FP4-routed buffer with FP8 shared experts")
        if x.ndim != 2 or x.size(1) != self.hidden or x.size(0) > self.num_max_tokens_per_rank:
            raise ValueError("expected input [M, hidden] within the registered token capacity")
        if x.device != self.x.device or x.dtype != torch.bfloat16:
            raise ValueError("expected BF16 input on the buffer's NPU")
        if fp4_scale_alg not in (0, 2) or fp8_scale_alg not in (0, 1):
            raise ValueError("expected FP4 scale algorithm 0 or 2 and FP8 scale algorithm 0 or 1")
        m = x.size(0)
        if m:
            x = x.contiguous()
            _C._dynamic_mx_quant_into(x, self.x[:m], self.x_sf[:m], fp4_scale_alg)
            _C._dynamic_mx_quant_into(x, self.shared_l1_acts[:m], self.shared_l1_acts_sf[:m], fp8_scale_alg)

    def prepare_w4_inputs(self, x: torch.Tensor, topk_idx: torch.Tensor, topk_weights: torch.Tensor) -> None:
        """Populate a regular W4 buffer from BF16 input and the selected routes.

        W4A4 uses scale algorithm 0 and a separate FP8 shared input. W4A8
        reuses one FP8 input (algorithm 1). Pass exactly the routed columns.
        EP8 can fuse contiguous BF16, int64 and FP32 inputs for up to
        1024 rows at H=I=1536, Top-12, or 128 rows for W4A4 at H=5120,
        I=2304, Top-6. Other inputs use the same quantization via CANN.
        """
        if (self.handle is None or self.m2_projected or self.mma_type == 'fp8xfp8+fp8xfp8' or
                self.num_shared_experts != 1 or (self.linear1_fp4 and not (self.linear2_fp4 and self.shared_w8a8))):
            raise ValueError("expected a regular W4A4 or W4A8 buffer with one W8A8 shared expert")
        if (x.ndim != 2 or x.shape[1] != self.hidden or x.shape[0] > self.num_max_tokens_per_rank or
                x.dtype != torch.bfloat16 or x.device != self.x.device):
            raise ValueError("expected BF16 input [M, hidden] on the buffer device within capacity")
        m = x.shape[0]
        if (topk_idx.shape != (m, self.num_topk) or topk_weights.shape != topk_idx.shape or
                topk_idx.device != x.device or topk_weights.device != x.device or
                topk_idx.dtype not in (torch.int32, torch.int64) or topk_weights.dtype not in (torch.float32, torch.bfloat16)):
            raise ValueError("expected integer indices and FP32 or BF16 probabilities [M, topk] on the input device")
        if not m:
            return
        regular = (m <= 1024 and self.num_experts == 512 and self.num_topk == 12 and
                   self.hidden == self.intermediate_hidden == 1536)
        deepseek = (m <= 128 and self.linear1_fp4 and self.num_experts == 384 and self.num_topk == 6 and
                    self.hidden == 5120 and self.intermediate_hidden == 2304)
        if ((regular or deepseek) and self.group.size() == 8 and
                x.is_contiguous() and topk_idx.is_contiguous() and topk_weights.is_contiguous() and
                topk_idx.dtype == torch.int64 and topk_weights.dtype == torch.float32):
            if _C._prepare_w4_inputs(x, topk_idx, topk_weights, self.topk_idx[:m], self.topk_weights[:m],
                                     self.x[:m], self.x_sf[:m], self.shared_l1_acts[:m], self.shared_l1_acts_sf[:m]):
                return
        if self.linear1_fp4:
            self.prepare_fp4_fp8_inputs(x)
        else:
            _C._dynamic_mx_quant_into(x.contiguous(), self.x[:m], self.x_sf[:m], 1)
        self.topk_idx[:m].copy_(topk_idx)
        self.topk_weights[:m].copy_(topk_weights)

    def destroy(self) -> None:
        """Drop this owner's references; views require another live owner of the allocation."""
        self.handle = None
        self.buffer = None
        self.group = None
        self.x = self.x_sf = None
        self.topk_idx = self.topk_weights = None
        self.shared_l1_acts = self.shared_l1_acts_sf = None
        self.shared_l2_acts = self.shared_l2_acts_sf = None
        self.l1_acts = self.l1_acts_sf = None
        self.l2_acts = self.l2_acts_sf = None
        self._expert_recv_count = None

    @property
    def expert_recv_count(self) -> torch.Tensor:
        return self._expert_recv_count

    @property
    def num_bytes(self) -> int:
        return self.buffer.nbytes


def _transform_weight_nz(t: torch.Tensor, native_fp4: bool) -> torch.Tensor:
    # Weights expanded on AIV use K32 groups. Native NZ uses 32-byte fragments.
    shape = t.shape
    num_packed_cols = 16 if t.dtype == torch.int8 and not native_fp4 else 32
    blocks = t.view(torch.uint8).reshape(
        *shape[:-2], shape[-2], shape[-1] // num_packed_cols, num_packed_cols)
    return blocks.transpose(-3, -2).contiguous().view(shape).view(t.dtype)


def _interleave_weights(t: torch.Tensor) -> torch.Tensor:
    # Gate/up pairs occupy one BLOCK_N block in both weight data and scale factors
    assert t.dim() in (2, 3)
    dtype = t.dtype
    if dtype == torch.float8_e4m3fn:
        t = t.view(torch.uint8)
    *batch, n, k = t.shape
    half = n // 2
    gran = BLOCK_N // 2
    assert n % 2 == 0 and half % gran == 0
    num_n_blocks = half // gran
    gate = t[..., :half, :].reshape(*batch, num_n_blocks, gran, k)
    up = t[..., half:, :].reshape(*batch, num_n_blocks, gran, k)
    return torch.stack((gate, up), dim=-3).reshape(*batch, num_n_blocks, BLOCK_N, k).view(dtype)


def _reshape_weights(t: torch.Tensor) -> torch.Tensor:
    assert t.dim() in (2, 3)
    *batch, n, k = t.shape
    assert n % BLOCK_N == 0
    return t.reshape(*batch, n // BLOCK_N, BLOCK_N, k)


def _scale_fp4_weight_sf(sf: torch.Tensor) -> torch.Tensor:
    # Internal dequant emits FP4 values divided by 64, so compensate once in the weight layout
    exponent_bias = 6
    max_finite_exponent = 254
    exponent = sf.view(torch.uint8)
    valid = (exponent <= max_finite_exponent - exponent_bias) | (exponent == 255)
    if not valid.all().item():
        raise ValueError('FP4 weight scale exponent must be 0..248 or 255')
    # Exponent 0 represents 2^-127; only 255 is a special value
    exponent = torch.where(exponent == 255, exponent, exponent + exponent_bias)
    return exponent.contiguous().view(torch.int16)


def transform_weights_for_mega_moe(
    l1_weights: tuple[torch.Tensor, torch.Tensor],
    l2_weights: tuple[torch.Tensor, torch.Tensor],
    activation: str = 'swiglu',
    mma_type: str = 'fp8xfp4'
) -> tuple[tuple[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]]:
    """Pack routed or shared (weight, scale) pairs for the given SymmBuffer MMA mode."""
    assert activation in ('swiglu', 'situglu'), f'Unsupported activation: {activation}'
    assert isinstance(l1_weights, tuple) and isinstance(l2_weights, tuple), 'Ascend MegaMoE requires FP4/FP8 weight-scale pairs'
    assert len(l1_weights) == len(l2_weights) == 2
    l1_w, l1_sf = l1_weights
    l2_w, l2_sf = l2_weights
    assert l1_w.shape[:-2] == l1_sf.shape[:-2] and l1_w.size(-2) == l1_sf.size(-2)
    assert l2_w.shape[:-2] == l2_sf.shape[:-2] and l2_w.size(-2) == l2_sf.size(-2)
    assert l1_w.dtype == l2_w.dtype
    assert l1_w.dtype in (torch.int8, torch.float8_e4m3fn)
    assert l1_sf.dtype == l2_sf.dtype == torch.int16
    assert l1_w.size(-1) * (2 if l1_w.dtype == torch.int8 else 1) == l1_sf.size(-1) * 64
    assert l2_w.size(-1) * (2 if l2_w.dtype == torch.int8 else 1) == l2_sf.size(-1) * 64
    linear1_fp4, linear2_fp4 = _mma_formats(mma_type)
    if mma_type == 'fp8xfp8+fp8xfp8' and l1_w.dtype != torch.float8_e4m3fn:
        raise ValueError('W8A8 requires float8_e4m3fn weights for both layers')
    l1_w = _interleave_weights(l1_w)
    l1_sf = _interleave_weights(l1_sf).transpose(-1, -2).contiguous()
    l2_w = _reshape_weights(l2_w)
    l2_sf = _reshape_weights(l2_sf).transpose(-1, -2).contiguous()
    l1_w, l2_w = _transform_weight_nz(l1_w, linear1_fp4), _transform_weight_nz(l2_w, linear2_fp4)
    if l1_w.dtype == torch.int8 and not linear1_fp4:
        l1_sf = _scale_fp4_weight_sf(l1_sf)
    if l2_w.dtype == torch.int8 and not linear2_fp4:
        l2_sf = _scale_fp4_weight_sf(l2_sf)
    return (l1_w, l1_sf), (l2_w, l2_sf)


def fp8_fp4_mega_moe(y: torch.Tensor,
                     l1_weights: tuple[torch.Tensor, torch.Tensor],
                     l2_weights: tuple[torch.Tensor, torch.Tensor],
                     sym_buffer: SymmBuffer,
                     shared_l1_weights: tuple[torch.Tensor, torch.Tensor] | None = None,
                     shared_l2_weights: tuple[torch.Tensor, torch.Tensor] | None = None,
                     cumulative_local_expert_recv_stats: torch.Tensor | None = None,
                     recipe: tuple[int, int, int] = (1, 1, 32),
                     activation: str | None = None,
                     activation_clamp: float | None = None,
                     fast_math: bool = True,
                     rms_weight: torch.Tensor | None = None,
                     *, rms_eps: float | None = None,
                     low_latency: bool | None = None,
                     situglu_betas: tuple[float, float] = (10.0, 10.0)) -> torch.Tensor | None:
    """Combine into BF16/FP32 y, optionally applying FP32 RMSNorm with matching rms_weight.

    Activation defaults to the SymmBuffer configuration. For SiTUGLU the two betas
    independently bound gate and up with beta * tanh(x / beta) before MX quantization.
    With a projected M2 buffer, y holds the latent routed result and the return
    value is the separate BF16 shared result, valid until the next buffer use.
    If `low_latency` is specified, all ranks in the group must pass the same value;
    `low_latency=True` requires `y.size(0) <= 4096` with unique experts per token.
    """
    assert sym_buffer.buffer is not None and sym_buffer.handle is not None
    return _C.fp8_fp4_mega_moe(
        y,
        l1_weights, l2_weights,
        shared_l1_weights, shared_l2_weights,
        cumulative_local_expert_recv_stats,
        sym_buffer.handle,
        sym_buffer.handle.buffer_ptrs, sym_buffer.group.rank(),
        sym_buffer.num_max_tokens_per_rank,
        sym_buffer.num_experts, sym_buffer.num_topk,
        sym_buffer.hidden, sym_buffer.intermediate_hidden, sym_buffer.num_shared_experts,
        recipe,
        sym_buffer.activation if activation is None else activation, activation_clamp,
        fast_math,
        rms_weight, rms_eps, low_latency, sym_buffer.mma_type, sym_buffer.shared_w8a8, *situglu_betas, sym_buffer.m2_projected
    )


def m2_mega_moe(x: torch.Tensor, topk_ids: torch.Tensor, gates: torch.Tensor,
                down_projection: torch.Tensor, up_projection: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
                l1_weights, l2_weights, shared_l1_weights, shared_l2_weights, sym_buffer: SymmBuffer,
                *, low_latency: bool | None = None, shared_input_stream: torch.npu.Stream | None = None,
                fused_input_prepare: bool = False, activation: str | None = None,
                situglu_betas: tuple[float, float] | None = None,
                cumulative_local_expert_recv_stats: torch.Tensor | None = None) -> torch.Tensor:
    """Project BF16 tokens, run routed and shared W8A8 experts together, and return BF16 [M,3072].

    down_projection is BF16 [3072,1536] in matmul order. Pass up_projection as
    a BF16 [3072,1536] weight in output-channel order to project the BF16
    combine result directly. On 32 AI cores with a contiguous ND weight,
    the BF16 path can fuse projection and shared add for 2 to 64 local
    decode tokens or 4096 to 32768 prefill tokens per rank. Passing
    low_latency=True also enables this fusion for 129 to 1023 local tokens.
    For an MXFP8 projection, pass (weight, scales)
    with shapes [3072,1536] and [3072,24]. For fixed MXFP8 weights, prepare
    the scales once when loading the model::

        w, sf = up_projection
        up_projection = (w, deep_gemm.transform_sf_into_required_layout(
            sf, 3072, 1536, (1, 1, 32), is_sfa=False))

    Transform both expert weight pairs with transform_weights_for_mega_moe before
    calling. gates[:, :12] contain routed probabilities and gates[:, 12] weights
    the local shared output after its second GEMM.

    activation selects 'situglu' or 'swiglu' for all routed and shared experts.
    Omit it to use the buffer's activation. Both modes reuse the same packed weights.
    For SiTUGLU, situglu_betas sets the positive, finite (gate_beta, up_beta)
    bounds and defaults to (10, 10). Use the same activation and parameters on every EP rank.

    To overlap shared input quantization with routed input preparation, pass a
    dedicated NPU stream on x.device created before graph capture. The current
    stream waits for the shared input before dispatch. Alternatively, set
    fused_input_prepare=True to run both branches in one mixed Cube/Vector kernel.
    For 1 to 8 local tokens, spare vector cores also stage the Top-12 routes.
    """
    if not sym_buffer.m2_projected or sym_buffer.handle is None:
        raise ValueError("expected a live projected M2 symmetric buffer")
    activation = sym_buffer.activation if activation is None else activation
    if activation not in ('situglu', 'swiglu'):
        raise ValueError(f'Unsupported activation: {activation}')
    if situglu_betas is None:
        situglu_betas = (10.0, 10.0)
    elif activation != 'situglu':
        raise ValueError("situglu_betas applies only to activation='situglu'")
    elif len(situglu_betas) != 2 or not all(math.isfinite(b) and b > 0 for b in situglu_betas):
        raise ValueError("situglu_betas must contain two finite positive values (gate, up)")
    if x.ndim != 2 or x.size(1) != 3072 or x.dtype != torch.bfloat16:
        raise ValueError("expected BF16 x [M,3072]")
    m = x.size(0)
    if m > sym_buffer.num_max_tokens_per_rank:
        raise ValueError("token count exceeds registered capacity")
    if topk_ids.shape != (m, 12) or topk_ids.dtype not in (torch.int32, torch.int64):
        raise ValueError("expected integer topk_ids [M,12]")
    if gates.shape != (m, 13) or gates.dtype not in (torch.bfloat16, torch.float32):
        raise ValueError("expected BF16 or FP32 gates [M,13]")
    if down_projection.shape != (3072, 1536) or down_projection.dtype != torch.bfloat16:
        raise ValueError("expected BF16 down_projection [3072,1536]")
    bf16_up = isinstance(up_projection, torch.Tensor)
    if bf16_up:
        if up_projection.shape != (3072, 1536) or up_projection.dtype != torch.bfloat16:
            raise ValueError("expected BF16 up_projection [3072,1536]")
        up_tensors = (up_projection,)
    else:
        up, sf = up_projection
        if up.shape != (3072, 1536) or up.dtype != torch.float8_e4m3fn or sf.shape != (3072, 24) or sf.dtype != torch.int16:
            raise ValueError("expected MXFP8 up projection [3072,1536] and packed int16 scales [3072,24]")
        up_tensors = (up, sf)
    tensors = (x, topk_ids, gates, down_projection, *up_tensors,
               *l1_weights, *l2_weights, *shared_l1_weights, *shared_l2_weights)
    if any(t.device != sym_buffer.x.device for t in tensors):
        raise ValueError("M2 inputs and projections must be on the symmetric buffer device")

    if fused_input_prepare and shared_input_stream is not None:
        raise ValueError("choose either fused_input_prepare or shared_input_stream")
    caller_stream = None
    if shared_input_stream is not None and m:
        if shared_input_stream.device != x.device:
            raise ValueError("shared_input_stream must be on the M2 input device")
        caller_stream = torch.npu.current_stream(x.device)
        # Fork before down projection; the side stream also observes the previous buffer use.
        shared_input_stream.wait_stream(caller_stream)
    routes = None
    if fused_input_prepare and 1 <= m <= 8:
        routes = (topk_ids, gates, sym_buffer.topk_idx[:m], sym_buffer.topk_weights[:m])
    else:
        sym_buffer.topk_idx[:m].copy_(topk_ids)
        sym_buffer.topk_weights[:m].copy_(gates[:, :12])
    routed = x.new_empty((m, 1536))
    if fused_input_prepare:
        # Combine can reuse the BF16 down-projection storage once its quantization has finished.
        _C._m2_prepare_inputs(x.contiguous(), down_projection.contiguous(), sym_buffer.x[:m], sym_buffer.x_sf[:m],
                              sym_buffer.shared_l1_acts[:m], sym_buffer.shared_l1_acts_sf[:m], routed, routes, low_latency is True)
    else:
        latent = x @ down_projection
        _C._dynamic_mx_quant_into(latent, sym_buffer.x[:m], sym_buffer.x_sf[:m], 1)
        with torch.npu.stream(shared_input_stream) if caller_stream is not None else nullcontext():
            _C._dynamic_mx_quant_into(x.contiguous(), sym_buffer.shared_l1_acts[:m], sym_buffer.shared_l1_acts_sf[:m], 1)
        if caller_stream is not None:
            caller_stream.wait_stream(shared_input_stream)
    shared = fp8_fp4_mega_moe(routed, l1_weights, l2_weights, sym_buffer,
                              shared_l1_weights, shared_l2_weights, cumulative_local_expert_recv_stats,
                              activation=activation, low_latency=low_latency, situglu_betas=situglu_betas)
    if m == 0:
        # Empty ranks still participate in dispatch and combine above.
        return torch.empty_like(x, memory_format=torch.contiguous_format)
    prefill_sum = 4096 <= m <= 32768 and low_latency is not True
    decode_sum = (2 <= m <= 64 and low_latency is not False) or (128 < m < 1024 and low_latency is True)
    if bf16_up and (decode_sum or prefill_sum):
        output = _C._m2_project_and_add_shared(routed, up_projection, shared, gates[:, 12])
        if output is not None:
            return output
    if bf16_up:
        projected = torch.nn.functional.linear(routed, up_projection)
    else:
        # Dispatch has retired, so its input storage can hold the quantized combine result.
        _C._dynamic_mx_quant_into(routed, sym_buffer.x[:m], sym_buffer.x_sf[:m], 1)
        projected = torch.empty_like(x, memory_format=torch.contiguous_format)
        _C.fp8_gemm_nt((sym_buffer.x[:m], sym_buffer.x_sf[:m]), up_projection, projected, recipe=(1, 1, 32))
    # The BF16 projection is a fresh tensor. Stream large batches in place
    # to avoid materializing both branches and the result in FP32.
    if m <= 64 or (bf16_up and (m <= 128 or prefill_sum or (low_latency is True and m < 1024))):
        _C._m2_shared_sum_(projected, shared, gates[:, 12])
        return projected
    return torch.addcmul(projected.float(), shared.float(), gates[:, 12:13].float()).bfloat16()
