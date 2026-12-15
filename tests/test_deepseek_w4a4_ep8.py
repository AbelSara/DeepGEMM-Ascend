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
    for m in (1, 2, 3, 4, 5, 17, 129):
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
            dist.barrier()
            if not rank:
                print('DeepSeek W4A4 input preparation passed on all 8 ranks')
        finally:
            buf.destroy()
    finally:
        dist.destroy_process_group()
