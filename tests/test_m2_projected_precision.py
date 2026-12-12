"""EP8 M2 regression using the projected CANN tolerances and a slot-ordered reference.

torchrun --standalone --nproc-per-node=8 tests/test_m2_projected_precision.py --compare-orders
"""
import argparse
import json
import os
from pathlib import Path

import torch
import torch.distributed as dist
import torch_npu

import deep_gemm as dg
from test_m2_projected_moe import quantize_activation
from test_m2_routed_moe import (CAPACITY, EXPERTS, HIDDEN, INTERMEDIATE, TOPK, W8A8,
                                align, gather, inputs, quantize, weights)


SIZES = (1, 2, 3, 4, 8, 16, 24, 32, 48, 63, 64, 65, 80, 96, 112, 127, 128, 129, 144, 160,
         192, 224, 255, 256, 257, 272, 288, 320, 352, 384, 416, 448, 480, 511, 512, 513,
         544, 576, 608, 640, 672, 704, 736, 767, 768, 769, 800, 832, 864, 896, 928, 960,
         992, 1023, 1024)
SEEDS = (127, 542, 983, 741, 1729, 2503)


def unpack_mx(pair):
    x, scale = pair
    shape = (*x.shape[:-1], x.shape[-1] // 64, 2)
    return x, scale.view(torch.uint8).reshape(shape).view(torch.float8_e8m0fnu)


def mx_linear(activation, weight):
    x, sx = unpack_mx(activation)
    w, sw = unpack_mx(weight)
    return torch_npu.npu_quant_matmul(x, w.t(), sw.transpose(0, 1), pertoken_scale=sx,
                                      output_dtype=torch.bfloat16, group_sizes=[1, 1, 32])


def expert(x, layers, activation, betas, prob=None):
    gate, up = mx_linear(quantize(x), layers[0]).float().chunk(2, dim=1)
    if activation == 'swiglu':
        act = torch.nn.functional.silu(gate) * up
    else:
        gate_beta, up_beta = betas
        act = (gate_beta * (gate / gate_beta).tanh()) * gate.sigmoid() * (up_beta * (up / up_beta).tanh())
    if prob is not None:
        act = act * prob  # Routed probability precedes the second MX quantization.
    return mx_linear(quantize_activation(act), layers[1])


def ordered_sum(parts):
    acc = torch.zeros_like(parts[:, 0])
    for slot in range(TOPK):
        acc = acc + parts[:, slot]
    return acc


def references(rank, raw, shared, down, up, x, ids, gates, activation, betas, compare_orders):
    if activation == 'situglu':
        # A Python float divisor can lower to multiplication by a rounded reciprocal.
        # Broadcast FP32 tensor divisors to preserve the reference division before MX rounding.
        betas = torch.tensor(betas, dtype=torch.float32, device=x.device).split(1)
    tokens = gather(x @ down)
    all_ids = gather(ids).cpu()
    prob = gather(gates[:, :TOPK].contiguous())
    contrib = tokens.new_zeros((len(tokens), TOPK, HIDDEN), dtype=torch.float32)
    local_experts = EXPERTS // dist.get_world_size()
    for e in range(local_experts):
        rows, slots = torch.where(all_ids == rank * local_experts + e)
        if not len(rows):
            continue
        rows, slots = rows.npu(), slots.npu()
        layers = [(w[e], sf[e]) for w, sf in raw]
        contrib[rows, slots] = expert(tokens[rows], layers, activation, betas, prob[rows, slots, None]).float()

    # Each (token, slot) has exactly one owner. Keep all slots separate across ranks.
    dist.all_reduce(contrib)
    parts = contrib.chunk(dist.get_world_size())[rank]
    shared_term = expert(x, shared, activation, betas).float() * gates[:, TOPK:].float()

    def finish(acc):
        projected = acc.bfloat16().npu() @ up.T
        return (projected.float() + shared_term).bfloat16()

    yield 'slot', finish(ordered_sum(parts))
    if compare_orders:
        yield 'sum', finish(contrib.sum(1).chunk(dist.get_world_size())[rank])
        order = ids.cpu().long().argsort(dim=1).npu()
        sorted_parts = parts[torch.arange(len(ids)).npu()[:, None], order]
        yield 'expert', finish(ordered_sum(sorted_parts))
        yield 'fp64', finish(parts.cpu().double().sum(1))


def measure(output, golden):
    # ops-transformer d64e4a3aa, test_mega_moe_projected_a5.py::check_dense_output
    assert output.shape == golden.shape and output.dtype == golden.dtype == torch.bfloat16
    actual, expected = output.float().cpu(), golden.float().cpu()
    assert actual.isfinite().all() and expected.isfinite().all()
    diff = (actual - expected).abs()
    rms = (diff.square().mean() / expected.square().mean()).sqrt().item()
    limit = 0.02 + 0.02 * expected.abs()
    exceed = int((diff > limit).sum())
    result = dict(size=diff.numel(), different=int((diff != 0).sum()), maximum=diff.max().item(),
                  rms=rms, exceed=exceed, ok=exceed == 0 and rms <= 0.01)
    if exceed:
        row, col = divmod(int((diff - limit).argmax()), diff.shape[1])
        result['worst'] = [row, col, actual[row, col].item(), expected[row, col].item(), limit[row, col].item()]
    return result


@torch.no_grad()
def run(args, rank, buf):
    raw = weights(rank, False)
    gen = torch.Generator(device='npu').manual_seed(2293)

    def matrix(n, k, scale):
        return torch.randn(n, k, generator=gen, dtype=torch.bfloat16, device='npu') * scale

    down, up = matrix(3072, HIDDEN, 0.02), matrix(3072, HIDDEN, 0.02)
    shared = (quantize(matrix(6144, 3072, 0.09)), quantize(matrix(3072, 3072, 0.02)))
    rw = dg.transform_weights_for_mega_moe(*raw, mma_type=W8A8, activation=buf.activation)
    sw = dg.transform_weights_for_mega_moe(*shared, mma_type=W8A8, activation=buf.activation)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    failures = {}
    with (args.output_dir / f'rank-{rank}.jsonl').open('w', buffering=1) as log:
        for index, seed in enumerate(args.seeds):
            for m in (args.sizes if index % 2 == 0 else args.sizes[::-1]):
                _, ids, prob = inputs(rank, m, seed, masked=False)
                ids = ids.int().contiguous()
                gates = torch.cat((prob, torch.full_like(prob[:, :1], 0.125)), dim=1)
                rng = torch.Generator().manual_seed(17 * seed + rank + m)
                x = torch.randn(m, 3072, generator=rng, dtype=torch.bfloat16).npu()
                counts = ids.cpu().flatten().bincount(minlength=EXPERTS).int().npu()
                dist.all_reduce(counts)
                local = counts.chunk(dist.get_world_size())[rank]
                for override in args.activations:
                    activation = buf.activation if override is None else override
                    betas = tuple(args.situglu_betas) if activation == 'situglu' else None
                    outputs = {}
                    for low in ((True, False) if index % 2 == 0 else (False, True)):
                        stats = torch.zeros_like(local)
                        y = dg.m2_mega_moe(x, ids, gates, down, up, *rw, *sw, buf, low_latency=low,
                                           fused_input_prepare=True, cumulative_local_expert_recv_stats=stats,
                                           activation=override, situglu_betas=betas)
                        align()
                        torch.testing.assert_close(stats.cpu(), local.cpu(), atol=0, rtol=0)
                        assert y.shape == (m, 3072) and y.dtype == torch.bfloat16 and y.isfinite().all()
                        outputs[low] = y.clone()
                    # Check equality before using one copy for both templates' error metrics.
                    torch.testing.assert_close(outputs[True], outputs[False], atol=0, rtol=0)
                    results = {}
                    for name, ref in references(rank, raw, shared, down, up, x, ids, gates, activation, betas, args.compare_orders):
                        results[name] = measure(outputs[True], ref)
                        failures[name] = failures.get(name, 0) + int(not results[name]['ok'])
                    print(json.dumps(dict(m=m, seed=seed, rank=rank, activation=activation, betas=betas, results=results)), file=log)
                    align()
            if rank == 0:
                print(f'Checked {len(args.sizes)} sizes for seed {seed}', flush=True)
    totals = torch.tensor(list(failures.values()), device='npu', dtype=torch.int32)
    dist.all_reduce(totals)
    failed = dict(zip(failures, totals.tolist()))
    if rank == 0:
        print(f'Failed rank outputs (slot required, other orders diagnostic): {failed}', flush=True)
    if failed['slot']:
        raise AssertionError(f"Slot-ordered reference failed on {failed['slot']} rank outputs")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sizes', nargs='+', type=int, default=SIZES)
    parser.add_argument('--seeds', nargs='+', type=int, default=SEEDS)
    parser.add_argument('--activations', nargs='+', choices=('situglu', 'swiglu'), default=[None],
                        help='per-call activation overrides tested on the same buffer')
    parser.add_argument('--buffer-activation', choices=('situglu', 'swiglu'))
    parser.add_argument('--situglu-betas', type=float, nargs=2, default=(10.0, 10.0))
    parser.add_argument('--output-dir', type=Path, default=Path('m2-precision'))
    parser.add_argument('--compare-orders', action='store_true', help='Also log three diagnostic reductions')
    args = parser.parse_args()
    if not all(1 <= m <= CAPACITY for m in args.sizes):
        parser.error(f'each size must be between 1 and {CAPACITY}')
    torch.npu.set_device(int(os.environ['LOCAL_RANK']))
    dist.init_process_group('hccl')
    try:
        if dist.get_world_size() != 8:
            parser.error('this regression requires EP8')
        buf = dg.SymmBuffer(dist.group.WORLD, EXPERTS, CAPACITY, TOPK, HIDDEN, INTERMEDIATE,
                            num_shared_experts=1, mma_type=W8A8, activation=args.buffer_activation, m2_projected=True)
        try:
            run(args, dist.get_rank(), buf)
        finally:
            buf.destroy()
    finally:
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
