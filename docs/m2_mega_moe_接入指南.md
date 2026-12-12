# M2 MegaMoE 接入指南（EP8）

模型侧调用 `deep_gemm.m2_mega_moe`，传入 BF16 隐状态、Top-12 专家 ID 和 13 列权重，得到 BF16 整层输出。算子内部完成路由降维、输入量化、专家分发与计算、归并、升维和共享专家加权。本文使用两层 W8A8、SiTUGLU 和 BF16 升维的配置。

## 1. 怎么开关低延迟模板

**在每次调用 `m2_mega_moe` 时传 `low_latency`。** 切换模板可以复用同一个 `SymmBuffer` 和同一套权重。这里的 `M` 是本次每卡输入的行数 `x.shape[0]`，不含 Top-12 展开，也不对 8 卡求和。

| 调用参数 | 实际行为 | M2 EP8 使用建议 |
| --- | --- | --- |
| `low_latency=True` | 强制开启低延迟模板 | 小批量 decode。每卡最多 4096 行，每个 token 的有效专家 ID 必须互不重复 |
| `low_latency=False` | 关闭低延迟，强制使用高吞吐模板 | 大批量 decode 和 prefill。任一卡超过 4096 行时，全组都用此值 |
| `low_latency=None` 或省略 | 由底层根据注册容量和专家配置选择 | 本文的 512 专家、EP8 配置会选高吞吐，即使每卡只有 1 行 |

**为什么默认没有开启低延迟？** 自动选择要求每卡本地专家数和预估计算块数都不超过 16。这里每卡有 `512 / 8 = 64` 个路由专家，第一项就不满足。将注册容量从 32768 改成 4096 也不会自动开启低延迟。要指定模板，直接传 Python 布尔值。

### 模型侧如何选择

对本文的 M2 EP8 配置，建议在模型侧用**全组每卡最大行数不超过 1024** 作为 decode 开启低延迟的条件。1024 是部署示例的切换点，底层自动选择逻辑和 4096 行的硬上限均未改变。自定义 beta 或路由分布明显变化时，应使用业务输入复测。

| 本次各卡中最大的 M | 建议传值 | 依据 |
| --- | --- | --- |
| 1～512 | `True` | 在 128～512 的 12 个实测档位中，低延迟整层 P50 均低于高吞吐 |
| 513～1024 | `True` | 640、768、1024 三档各测了 3 组路由，低延迟 P50 分别低 5.29%、5.51%、2.91% |
| 1025～4096 | 先用 `False` | 两种模板都支持，本轮未测这一区间的性能 |
| 4097～注册容量 | `False` | 已超过低延迟模板上限，强制开启会触发断言 |

以上两种模板的时延数据来自此前的查表版本，使用 Ascend 950DT、注册容量 4096、默认 beta、BF16 升维和融合输入准备。每卡 512 行时，低延迟和高吞吐的整层 P50 分别为 368.13 和 394.71 µs。使用第 2 节的 32768 注册容量补测 128、256、384、512 行，低延迟也都更快，其中 512 行分别为 365.18 和 391.43 µs。

免查表 decode 基线使用相同的 M2 规格，在 Ascend 950DT EP8 上与 CANN 投影版比较整层时延。对每卡 1～1023 行中的 54 个重点档位，各测 6 个路由种子，每档的平均 P50 和 P95 均低于 CANN。P50 节省 0.93%～32.66%，其中 960 行的 P95 仅领先 0.06%。另用一个独立种子逐一测试 1～1023 行，1023 档 P50 均低于 CANN。

同一个 EP 组的所有 rank 必须采用相同的模板选择，并按相同顺序调用。某个 rank 本轮 `M=0` 时也要传空张量参与通信。若各卡行数不同，使用调度器已知的全组最大行数统一决策。只有在各卡行数相同时，才能直接用本卡 `x.shape[0]`。例如一张卡有 64 行、另一张卡有 512 行，按示例策略全组传 `True`。

如果调度器没有提供全组行数，接入调试时可以在图捕获之外用以下代码求最大值。它会额外引入一次集合通信和主机同步，性能敏感的 decode 建议直接复用调度器信息。

```python
# 在第 2 节建组后、每轮调用前，由所有 rank 一起执行
m = torch.tensor([hidden_states.shape[0]], device=hidden_states.device, dtype=torch.int32)
dist.all_reduce(m, op=dist.ReduceOp.MAX, group=ep_group)
ep_max_m = m.item()
```

## 2. 初始化通信缓冲区

在模型初始化阶段创建一次。以下示例假设单机 8 卡、每个进程绑定一张 NPU，整个进程组就是 EP 组。已初始化分布式环境的模型可直接使用现有的 HCCL EP 组，跳过设备绑定和建组。

```python
import os
import torch
import torch.distributed as dist
import torch_npu
import deep_gemm as dg

torch.npu.set_device(int(os.environ["LOCAL_RANK"]))
dist.init_process_group(backend="hccl")
ep_group = dist.group.WORLD
assert ep_group.size() == 8

mma_type = "fp8xfp8+fp8xfp8"
sym_buffer = dg.SymmBuffer(
    group=ep_group,
    num_experts=512,
    num_max_tokens_per_rank=32768,
    num_topk=12,
    hidden=1536,
    intermediate_hidden=1536,
    num_shared_experts=1,
    mma_type=mma_type,
    activation="situglu",
    m2_projected=True,
)
```

- `num_max_tokens_per_rank` 是**每卡注册容量**。仅服务 4K 以内的请求时可填 4096，需要覆盖 32K 时填 32768。两种模板都要求本次 `M` 不超过该容量。
- `hidden=1536` 描述降维后的路由分支。原始输入和共享分支宽度均为 3072。
- 当前 M2 接口要求一个共享专家。保留 `shared_w8a8=False` 的默认值，两条分支已由 `mma_type` 指定为 W8A8。`shared_w8a8=True` 用于 FP4 路由配 FP8 共享的其他配置。
- 各 rank 按相同顺序创建并复用缓冲区。同一个缓冲区包含可写临时数据，避免多个请求在不同流上并发覆盖。

## 3. 加载并转换权重

下表给出**转换前**本卡的权重布局。每个专家层传入一对 `(weight, scale)`，权重为 `torch.float8_e4m3fn`，scale 为 `torch.int16`。沿 K 维每 32 个元素一个 UE8M0 scale，两个相邻 scale 打包为一个 INT16，所以 scale 的末维是 `K / 64`。

| 模型变量 | 权重 shape | 打包后的 scale shape |
| --- | --- | --- |
| `routed_w1` | `[64, 3072, 1536]` | `[64, 3072, 24]` |
| `routed_w2` | `[64, 1536, 1536]` | `[64, 1536, 24]` |
| `shared_w1` | `[6144, 3072]` | `[6144, 48]` |
| `shared_w2` | `[3072, 3072]` | `[3072, 48]` |

每个 EP rank 按全局 ID 顺序持有连续的 64 个路由专家。EP 组内第 `r` 个 rank 对应 ID `64*r` 到 `64*r+63`。两条分支的 Linear1 都沿输出通道按前半 gate、后半 up 排列，scale 顺序相同。共享权重没有前置的专家维。

在加载每层权重后执行一次转换，推理时复用结果。下面的 `*_w1`、`*_w2` 和 `*_scale` 由模型加载器提供，均位于当前 NPU。

```python
routed_l1, routed_l2 = dg.transform_weights_for_mega_moe(
    (routed_w1, routed_w1_scale),
    (routed_w2, routed_w2_scale),
    activation="situglu", mma_type=mma_type,
)
shared_l1, shared_l2 = dg.transform_weights_for_mega_moe(
    (shared_w1, shared_w1_scale),
    (shared_w2, shared_w2_scale),
    activation="situglu", mma_type=mma_type,
)
```

两个 BF16 投影矩阵直接传给整层接口。虽然 shape 都是 `[3072, 1536]`，但乘法方向不同。

| 参数 | 算子内部的等价计算 | 对接 PyTorch 权重时 |
| --- | --- | --- |
| `down_projection` | `x @ down_projection` | 若来自 `nn.Linear(3072, 1536)`，加载时取 `weight.T.contiguous()` |
| `up_projection` | `routed_out @ up_projection.T` | 若来自 `nn.Linear(1536, 3072)`，直接用 `weight` |

## 4. 每次 Forward 调用

所有张量和 `sym_buffer` 要在同一张 NPU 上。接口接收原始 BF16 输入，调用者无需提前量化输入或手动填写通信缓冲区。

| 参数 | shape | dtype | 含义 |
| --- | --- | --- | --- |
| `x` | `[M, 3072]` | BF16 | 原始隐状态 |
| `topk_ids` | `[M, 12]` | INT32 / INT64 | 全局路由专家 ID，范围 0～511。`-1` 表示忽略对应路线 |
| `gates` | `[M, 13]` | FP32 / BF16 | 前 12 列与 ID 逐列对应，第 13 列是共享专家权重 |
| 返回值 | `[M, 3072]` | BF16 | 已完成升维和共享加权的整层输出 |

若模型的 `top12_prob` 已有 13 列，直接用 `gates = top12_prob`。若模型提供 12 列路由权重 `routed_prob` 和一个所有 token 共用的 Python 标量 `shared_weight`，则按下面的方式补齐最后一列。两种方式选一种。

```python
gates = torch.cat(
    (routed_prob, torch.full_like(routed_prob[:, :1], shared_weight)),
    dim=1,
)
```

以下调用使用本轮全组最大行数 `ep_max_m`，并假设每个 token 的有效专家 ID 互不重复。需要固定模板时，把 `use_low_latency` 直接设为 `True` 或 `False` 即可，不需要计算 `ep_max_m`。

```python
use_low_latency = ep_max_m <= 1024

output = dg.m2_mega_moe(
    x=hidden_states,
    topk_ids=top12_ids,
    gates=gates,
    down_projection=down_projection,
    up_projection=up_projection,
    l1_weights=routed_l1,
    l2_weights=routed_l2,
    shared_l1_weights=shared_l1,
    shared_l2_weights=shared_l2,
    sym_buffer=sym_buffer,
    low_latency=use_low_latency,
    fused_input_prepare=True,
    activation="situglu",
    situglu_betas=(10.0, 10.0),
)
```

- `low_latency` 控制专家计算和通信模板。`fused_input_prepare=True` 独立控制入口降维和量化融合，两种模板都能使用。启用时不要同时传 `shared_input_stream`。
- `activation` 可选 `"situglu"` 和 `"swiglu"`。投影版缓冲区默认使用 SiTUGLU，单次调用可以覆盖缓冲区的设置。SwiGLU 计算 `silu(gate) * up`，调用时省略 `situglu_betas`。切换激活可复用现有权重和缓冲区，各 rank 须一致，图模式需重新捕获。
- `situglu_betas=(gate_beta, up_beta)` 对路由和共享专家同时生效。两个值都要是有限正数，各 rank 传相同值。M2 低延迟模板对所有支持的 beta 直接计算 SiTUGLU。满足分工条件的高吞吐模板在两个值都为 10 时使用查表优化。
- M2 EP8 低延迟模板在本卡超过 64 行时，元数据就绪后，路由专家 Linear1 每四批中的前三批由 AIV0 完成激活、路由加权和量化，第四批由 AIV1 处理。AIV1 同时负责分发、共享专家后处理及结果回传。此分工在核内完成，无需额外参数或模型侧双流。
- 显式传 `low_latency=True` 且使用 BF16 升维时，每卡 129～1023 行可以在升维 GEMM 内完成共享加权。再启用 `fused_input_prepare=True`，每卡 384～1023 行的输入降维使用 `128 × 256 × 256` 分块，按 12 KiB 分组搬运并量化。
- 路由权重在 Linear2 输入量化前乘入。共享权重在共享 Linear2 输出后乘入，再与升维结果相加。模型侧直接使用 `output`，避免重复加权或再次叠加共享专家。
- 使用 NPU Graph 时，在捕获前确定模板和 beta。切换时使用对应配置已经捕获的图，或重新捕获。重放旧图不会重新执行 Python 选择逻辑。

## 5. 按 CANN 投影版标准验证整层精度

免查表 decode 基线在上述 54 档、6 个种子和 8 个 rank 上共验证 2592 份逐卡输出，与按 Top-12 槽位顺序累加的参考逐元素一致，通过 CANN 投影版精度门限。

算子版本 `77290b5` 在 Ascend 950DT EP8 上，按 Top-12 槽位顺序做 FP32 累加时，低延迟和高吞吐两种模板各通过 **2640/2640** 份逐卡输出。两种模板的输出完全相同，专家接收计数均正确。其他求和方式有少量元素超差，详见下表。

### 复测方法

安装当前分支并配置好单机 8 卡环境后，在仓库根目录运行[整层精度回归脚本](../tests/test_m2_projected_precision.py)。脚本生成输入和权重，无需模型检查点。

```bash
torchrun --standalone --nproc-per-node=8 tests/test_m2_projected_precision.py \
    --compare-orders --output-dir m2-precision
```

默认覆盖每卡 1～1024 行的 55 个档位，包含 63/64/65、127/128/129、255/256/257、511/512/513 和 1023/1024 等边界。6 个随机种子为 `127 542 983 741 1729 2503`。每组各卡行数相同，使用随机路由，12 个槽位全部有效。注册容量为 4096，ID 为 INT32，权重系数为 FP32，共享系数固定为 0.125。两条专家分支均用 W8A8，启用融合输入准备、BF16 降升维及 `situglu_betas=(10.0, 10.0)`。

可用 `--sizes 384 544 960 --seeds 741 1729` 缩小范围。每卡写入一个 `rank-<rank>.jsonl` 文件，每行对应一组 M 和种子。脚本先核对两种模板的输出完全相等，再用一份输出计算误差。`slot` 是验收项，任一逐卡输出未通过时脚本报错。`--compare-orders` 额外报告 `sum`、`expert`、`fp64` 三个对照项的超差数和位置，省略时只跑主参考。

### 参考计算和门限

参考计算使用 PyTorch 和 `torch_npu.npu_quant_matmul` 逐专家重算，不调用 MegaMoE 内核生成参考输出。路由权重在 Linear2 输入量化前乘入。每个 token 的 12 路 BF16 结果按 `topk_ids` 列号 0～11 放回原位，依次用 FP32 相加，最后转一次 BF16。升维输出为 BF16。最后按 `(projected.float() + shared.float() * gates[:, 12:13].float()).bfloat16()` 合入共享专家结果。

验收门限取自 CANN `ops-transformer@d64e4a3aa` 的 `mc2/mega_moe/tests/torch_extension/test_mega_moe_projected_a5.py` 中的 `check_dense_output`。CANN 投影版的参考计算在 Linear2 后加权，DeepGEMM 在 Linear2 输入量化前加权。因此这里采用 CANN 的判定条件，Golden 按 DeepGEMM 的计算顺序独立生成。

- 每个本地专家的接收计数必须与路由 ID 统计完全一致。输出和参考均为有限的 BF16 张量，形状为 `[M, 3072]`。
- 每个元素都要满足 `abs(actual - golden) <= 0.02 + 0.02 * abs(golden)`，不允许按比例忽略超差点。
- 每卡整层相对 RMS 必须满足 `sqrt(mean((actual - golden)²) / mean(golden²)) <= 0.01`。

### 同一批输出更换求和方式的结果

55 档 × 6 个种子 × 8 卡，共 2640 份输出、3,257,155,584 个 BF16 元素。两种模板只计一次。下表仅改变参考计算中 12 路结果的求和顺序或精度，所有门限保持一致。

| 参考计算的归并方式 | 通过的逐卡输出 | 不同元素数 | 超差元素数 | 最大绝对差 | 最大相对 RMS |
| --- | ---: | ---: | ---: | ---: | ---: |
| **按 Top-12 槽位依次累加 FP32（验收）** | **2640/2640** | **0** | **0** | **0** | **0%** |
| 原测试的 `sum(dim=1)` | 2637/2640 | 1666 | 3 | 0.125 | 0.0056655% |
| 按全局专家 ID 升序累加 FP32 | 2638/2640 | 1463 | 2 | 0.125 | 0.0056655% |
| 仅归并改用 CPU FP64 再转 BF16 | 2639/2640 | 1381 | 1 | 0.125 | 0.0061819% |

原 `sum(dim=1)` 参考的 3 个超差点如下。rank、token 和输出列均从 0 开始。按专家 ID 累加时后两处仍超差，CPU FP64 归并时仅最后一处超差。

| 每卡 M | 种子 | rank | token | 输出列 | 实测 | 原参考 | 绝对差 | 允许误差 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 384 | 1729 | 3 | 43 | 2446 | -0.515625 | -0.484375 | 0.03125 | 0.0296875 |
| 544 | 741 | 4 | 168 | 462 | -0.328125 | -0.359375 | 0.03125 | 0.0271875 |
| 960 | 1729 | 5 | 387 | 207 | -0.468750 | -0.437500 | 0.03125 | 0.0287500 |

以第一处为例，归并通道 714 的结果接近相邻 BF16 数的中点。两种 FP32 求和顺序转回 BF16 后分别为 2.734375 和 2.75。升维后对应输出列分别为 -4.1875 和 -4.15625，再加上相同的共享项 3.671875，最终差值 0.03125 超过该元素的容差。对上述三组输入回放优化前的 `982285a`，两版的 24 对逐卡输出完全相同。本次验收只覆盖上述输入、配置和指定的归并顺序。

## 6. 补充边界测试与释放资源

原有[投影版测试脚本](../tests/test_m2_projected_moe.py)可补测屏蔽路由、单独的共享和路由分支，以及 4096 行上限两侧的行为。它使用归一化平方误差小于 `5e-6` 的检查，与第 5 节的 CANN 逐元素和相对 RMS 验收分开统计。

```bash
torchrun --standalone --nproc-per-node=8 tests/test_m2_projected_moe.py \
    --task precision --bf16-up --fused-inputs --betas 10 10 \
    --sizes 1 64 256 512 4096 4097 --seeds 127 542 --output m2-precision.json
```

查看 `M2_PROJECTED` 日志或输出 JSON 的 `low` 字段。`true` 表示低延迟，`false` 表示高吞吐。脚本显式运行两种模板，超过 4096 行时只运行高吞吐。要在目标机器上比较时延，将 `--task precision` 改成 `--task perf`，并换一个输出文件名。

当所有使用该缓冲区的推理和图重放都完成后，可按以下顺序清理。若通信组由框架管理，交给框架销毁。已注册的缓冲区内存保留在进程池中，`destroy()` 释放当前对象持有的引用。

```python
torch.npu.synchronize()
dist.barrier(group=ep_group)
sym_buffer.destroy()
dist.destroy_process_group()  # 仅在本示例自行初始化且不再需要通信时调用
```

相关实现可查阅 [Python 接口与权重转换](../deep_gemm/mega/inference.py)、[模板选择逻辑](../csrc/jit_kernels/mega_moe.hpp)、[模板容量常量](../deep_gemm/include/deep_gemm/layout/mega_moe.hpp) 和 [EP8 测试脚本](../tests/test_m2_projected_moe.py)。
