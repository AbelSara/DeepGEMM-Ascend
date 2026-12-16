"""DeepSeek Top-6 with a fused W8A8 shared expert.

torchrun --standalone --nproc-per-node=8 tests/test_deepseek_w4a4_ep8.py
"""

import os

import torch
import torch.distributed as dist
import torch_npu

import deep_gemm as dg
from test_m2_routed_moe import quantize


def check_prepare(buf, rank):
    gen = torch.Generator(device='npu').manual_seed(127 + rank)
    for m in (1, 2, 3, 4, 5, 17, 32, 63, 64, 65, 127, 128, 129):
        for narrow in (False, True):
            x = torch.randn((m, 5120 + 32 * narrow), device='npu', dtype=torch.bfloat16, generator=gen)[:, :5120]
            prob, ids = torch.randn((m, 384), device='npu', generator=gen).topk(6, sorted=False)
            ids[0, 0] = -1
            if narrow:
                ids, prob = ids.int(), prob.bfloat16()
            buf.prepare_w4_inputs(x, ids, prob)
            assert torch.equal(buf.topk_idx[:m], ids.long())
            assert torch.equal(buf.topk_weights[:m], prob.float())
            for fp4, values, scales in ((True, buf.x, buf.x_sf), (False, buf.shared_l1_acts, buf.shared_l1_acts_sf)):
                ref, sf = quantize(x.contiguous(), fp4)
                assert torch.equal(values[:m].view(torch.uint8), ref.view(torch.uint8))
                assert torch.equal(scales[:m], sf)


def check_schedules(buf, rank):
    # Compare with the throughput schedule on the same data and rank-local
    # weights. Include a hot destination and mixed per-rank dispatch choices.
    shapes = [(4608, 5120), (5120, 2304)]
    gen = torch.Generator(device='npu').manual_seed(2017 + rank)
    raw = []
    for n, k in shapes:
        pairs = [quantize(torch.randn((n, k), generator=gen, device='npu', dtype=torch.bfloat16) * 0.05, True)
                 for _ in range(48)]
        raw.append(tuple(torch.stack(values) for values in zip(*pairs)))
    gen.manual_seed(401)
    shared = [quantize(torch.randn(shape, generator=gen, device='npu', dtype=torch.bfloat16) * 0.05)
              for shape in shapes]
    routed = dg.transform_weights_for_mega_moe(*raw, mma_type=buf.mma_type)
    local = dg.transform_weights_for_mega_moe(*shared, mma_type=buf.mma_type)
    gen.manual_seed(541 + rank)
    for size in (1, 2, 3, 4, 5, 16, 32, 63, 64, 65, 127, 128, 129,
                 (1, 4, 5, 32, 64, 65, 128, 129), 1025, 2048, 3072, 4096,
                 (4, 128, 1024, 1025, 1536, 2048, 3072, 4096)):
        m = size[rank] if isinstance(size, tuple) else size
        x = torch.randn((m, 5120), device='npu', dtype=torch.bfloat16, generator=gen)
        logits, ids = torch.randn((m, 384), device='npu', generator=gen).topk(6)
        if size in (2, 4, 16, 64):
            ids[:] = torch.arange(6, device='npu')
            ids[0, ::2] = -1
        buf.prepare_w4_inputs(x, ids, logits.softmax(-1))
        expected = torch.empty_like(x)
        actual = torch.empty_like(x)
        for ll, out in ((False, expected), (True, actual)):
            out.fill_(float('nan'))
            dg.fp8_fp4_mega_moe(out, *routed, buf, *local, activation='swiglu', activation_clamp=7.,
                                low_latency=ll)
        assert torch.isfinite(actual).all() and torch.equal(expected, actual), (rank, size)

    # Compare wide prefill with the same rows scheduled in small batches.
    # Chunk all ranks the same number of times, including across the cutover.
    for size in (4097, 6144, 6145, 6146, (4096, 4097, 6143, 6144, 8192, 12288, 16384, 32768),
                 (6143, 6144, 6145, 8193, 16385, 20480, 24576, 32767), 32768):
        m = size[rank] if isinstance(size, tuple) else size
        x = torch.randn((m, 5120), device='npu', dtype=torch.bfloat16, generator=gen)
        logits, ids = torch.randn((m, 384), device='npu', generator=gen).topk(6)
        prob = logits.softmax(-1)
        if size == 6144:
            # Rank 0 wraps the input ring, rank 1 receives one block, and
            # rank 2 receives exactly 48 blocks. The other ranks receive none.
            ids[:] = torch.arange(6, device='npu')
            ids[0, 0] = 48
            ids[1:257] = torch.arange(96, 102, device='npu')
        elif size == 6145:
            # Adjacent tokens alternate between dense, sparse and shared-only
            # combines. The same lane must forget validity when it changes token.
            ids[::3, 1::2] = -1
            ids[1::7] = -1
            ids[2::11, 0] = -1
        elif size == 6146:
            # Follow full blocks with 32 remote experts of lengths 1 through 32.
            # Rotated lanes with no rows must still publish send completion.
            ids[:] = rank * 48 + torch.arange(6, device='npu')
            tails = [i for i in range(32) for _ in range(i + 1)]
            ids[:len(tails), 0] = ((rank + 1) % 8) * 48 + 6 + torch.tensor(tails, device='npu')
        elif isinstance(size, tuple):
            ids[::8] = torch.arange(6, device='npu')
            ids[::16, ::2] = -1

        def prefill(rows):
            buf.prepare_w4_inputs(x[rows], ids[rows], prob[rows])
            out = torch.full_like(x[rows], float('nan'))
            dg.fp8_fp4_mega_moe(out, *routed, buf, *local, activation='swiglu', activation_clamp=7.,
                                low_latency=False)
            return out

        actual = prefill(slice(None))
        assert torch.isfinite(actual).all()
        for i in range(8):
            rows = slice(m * i // 8, m * (i + 1) // 8)
            assert torch.equal(actual[rows], prefill(rows)), (rank, size, i)


if __name__ == '__main__':
    rank = int(os.environ['LOCAL_RANK'])
    torch.npu.set_device(rank)
    dist.init_process_group('hccl')
    try:
        assert dist.get_world_size() == 8
        buf = dg.SymmBuffer(dist.group.WORLD, 384, 32768, 6, 5120, 2304, num_shared_experts=1,
                            mma_type='fp4xfp4+fp4xfp4', shared_w8a8=True)
        try:
            check_prepare(buf, rank)
            check_schedules(buf, rank)
            dist.barrier()
            if not rank:
                print('DeepSeek W4A4 input preparation and schedules passed on all 8 ranks')
        finally:
            buf.destroy()
    finally:
        dist.destroy_process_group()
