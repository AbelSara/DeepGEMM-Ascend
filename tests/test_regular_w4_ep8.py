"""EP8 regular W4A4 and W4A8 regression with one local W8A8 shared expert.

torchrun --standalone --nproc-per-node=8 tests/test_regular_w4_ep8.py
"""
import os

import torch
import torch.distributed as dist

import deep_gemm as dg
from generators import _FP4_BYTE_LUT, _FP4_VALUES, ceil_to_ue8m0
from test_m2_projected_moe import quantize_activation
from test_m2_projected_precision import expert, measure, mx_linear, ordered_sum
from test_m2_routed_moe import (CAPACITY, EXPERTS, HIDDEN, INTERMEDIATE, TOPK,
                                align, gather, inputs, quantize, weights)


def expand_fp4(pair, lut):
    # All E2M1 values are exact in E4M3. Keep the original MX exponents.
    data, sf = pair
    return lut[data.view(torch.uint8).long()].flatten(-2).to(torch.float8_e4m3fn), sf


def quantize_intermediate_fp4(act):
    # Round to BF16 before rounding halfway cases to even in E2M1.
    groups = act.unflatten(-1, (-1, 32))
    scale = ceil_to_ue8m0(groups.abs().amax(-1).clamp_min(1e-4) / 6)
    normalized = (groups / scale.unsqueeze(-1)).bfloat16().float()
    mag = normalized.abs()
    code = torch.zeros_like(mag, dtype=torch.int32)
    for i, mid in enumerate((0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)):
        code += (mag >= mid) if i % 2 else (mag > mid)
    values = torch.tensor(_FP4_VALUES[:8], device=act.device)[code.long()] * normalized.sign()
    packed = (scale.view(torch.int32) // 2**23).to(torch.uint8).contiguous().view(torch.int16)
    return values.flatten(-2).to(torch.float8_e4m3fn), packed


def reference(rank, raw, shared, x, ids, prob, fp4, activation, betas):
    lut = torch.tensor(_FP4_BYTE_LUT, dtype=torch.float32, device=x.device)
    betas = torch.tensor(betas, dtype=torch.float32, device=x.device).split(1)
    tokens, all_ids, gates = gather(x), gather(ids).cpu(), gather(prob)
    parts = x.new_zeros((len(tokens), TOPK, HIDDEN), dtype=torch.float32)
    local_experts = EXPERTS // dist.get_world_size()
    for e in range(local_experts):
        rows, slots = torch.where(all_ids == rank * local_experts + e)
        if not len(rows):
            continue
        rows, slots = rows.npu(), slots.npu()
        w1, w2 = [expand_fp4((w[e], sf[e]), lut) for w, sf in raw]
        q = quantize(tokens[rows], fp4)
        gate, up = mx_linear(expand_fp4(q, lut) if fp4 else q, w1).float().chunk(2, dim=-1)
        if activation == 'situglu':
            g, u = betas
            act = (g * (gate / g).tanh()) * gate.sigmoid() * (u * (up / u).tanh())
        else:
            act = torch.nn.functional.silu(gate) * up
        act *= gates[rows, slots, None]
        q_act = quantize_intermediate_fp4(act) if fp4 else quantize_activation(act)
        parts[rows, slots] = mx_linear(q_act, w2).float()
    dist.all_reduce(parts)
    routed = ordered_sum(parts.chunk(dist.get_world_size())[rank])
    return (routed + expert(x, shared, activation, betas).float()).bfloat16()


def check_prepare(buf, rank, fp4):
    # Validate both the fused path and the CANN fallback, including partial
    # route tiles, ignored routes and narrow views into a wider input.
    for m in (1, 5, 17, 31, 128, 129, 1023, 1024, 1025):
        x, ids, prob = inputs(rank, m, 542, masked=True)
        if m == 31:
            x = torch.cat((x, x), dim=1)[:, :HIDDEN]
            ids = ids.int()
            prob = prob.bfloat16()
        buf.prepare_w4_inputs(x, ids, prob)
        assert torch.equal(buf.topk_idx[:m], ids.long())
        assert torch.equal(buf.topk_weights[:m], prob.float())
        data, sf = quantize(x.contiguous(), fp4)
        assert torch.equal(buf.x[:m].view(torch.uint8), data.view(torch.uint8))
        assert torch.equal(buf.x_sf[:m], sf)
        if fp4:
            shared, shared_sf = quantize(x.contiguous())
            assert torch.equal(buf.shared_l1_acts[:m].view(torch.uint8), shared.view(torch.uint8))
            assert torch.equal(buf.shared_l1_acts_sf[:m], shared_sf)
    try:
        buf.prepare_w4_inputs(x, ids, prob[:, :-1])
    except ValueError:
        pass
    else:
        raise AssertionError('expected exactly Top-12 route probabilities')


@torch.no_grad()
def run(rank):
    raw = weights(rank, True)
    gen = torch.Generator(device='npu').manual_seed(2293)
    shared = [quantize(torch.randn(n, k, generator=gen, device='npu', dtype=torch.bfloat16) * scale)
              for n, k, scale in ((2 * INTERMEDIATE, HIDDEN, 0.15), (HIDDEN, INTERMEDIATE, 0.03))]
    for fp4, mma in ((True, 'fp4xfp4+fp4xfp4'), (False, 'fp8xfp4+fp8xfp4')):
        routed = dg.transform_weights_for_mega_moe(*raw, mma_type=mma)
        local = dg.transform_weights_for_mega_moe(*shared, mma_type=mma)
        buf = dg.SymmBuffer(dist.group.WORLD, EXPERTS, CAPACITY, TOPK, HIDDEN, INTERMEDIATE,
                            num_shared_experts=1, mma_type=mma, shared_w8a8=fp4)
        try:
            check_prepare(buf, rank, fp4)
            # With uneven input, different ranks select different return schedules.
            sizes = (1, 3, 4, 16, 17, 64, 65, 128, 129, 256, 384, 960, 1024, 1025, 2048, 4096,
                     (32, 63, 64, 65, 128, 129, 512, 1024), (1, 3, 4, 16, 17, 129, 512, 1024),
                     (1026, 1152, 1279, 1536, 2048, 3072, 3968, 4096))
            for size in sizes:
                m = size[rank] if isinstance(size, tuple) else size
                x, ids, prob = inputs(rank, m, 127, masked=size in (4, 17, 65, 129, 960, 2048))
                if size == 64:
                    # Keep the original input preparation under test.
                    if fp4:
                        buf.prepare_fp4_fp8_inputs(x)
                    else:
                        buf.x[:m], buf.x_sf[:m] = quantize(x)
                    buf.topk_idx[:m], buf.topk_weights[:m] = ids, prob
                else:
                    buf.prepare_w4_inputs(x, ids, prob)
                # Exercise the lookup and arithmetic fallback using the same binary.
                cases = [('situglu', (10., 10.))]
                if size in (384, 4096):
                    cases.extend([('situglu', (7., 11.)), ('swiglu', (10., 10.))])
                for activation, betas in cases:
                    out = torch.empty_like(x)
                    dg.fp8_fp4_mega_moe(out, *routed, buf, *local, activation=activation,
                                        situglu_betas=betas, low_latency=m <= 1025)
                    align()
                    # The reference all-gather needs equal sample counts on all ranks.
                    # Repeat rows for short ranks so every local row is still covered.
                    samples = 32 if isinstance(size, tuple) else min(m, 32)
                    rows = torch.linspace(0, m - 1, samples).round().long().npu()
                    ref = reference(rank, raw, shared, x[rows], ids[rows], prob[rows], fp4, activation, betas)
                    result = measure(out[rows], ref)
                    assert result['ok'] and out.isfinite().all(), (rank, mma, m, activation, betas, result)
                    if not rank:
                        print(mma, m, activation, betas, result, flush=True)
            align()
        finally:
            buf.destroy()


if __name__ == '__main__':
    local_rank = int(os.environ['LOCAL_RANK'])
    torch.npu.set_device(local_rank)
    dist.init_process_group('hccl')
    try:
        assert dist.get_world_size() == 8
        run(dist.get_rank())
    finally:
        dist.destroy_process_group()
