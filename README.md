# myvllm

一个用于理解 LLM 推理引擎的单卡 Python 项目。用 Qwen3-0.6B 实现了手写 greedy 生成、分页 KV Cache、连续批处理、Chunked Prefill、每轮 token 预算和按需 KV 块分配。模型验证逐 token 对照项目输出与 Transformers 动态缓存的单请求结果。

## 快速开始

已在 Ubuntu 24.04 WSL、Python 3.12、GTX 1650 Ti 4 GB 上验证。以下命令在项目根目录运行。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install 'torch==2.11.0+cu128' --index-url https://download.pytorch.org/whl/cu128
python -m pip install 'transformers==4.57.6'
python check_cuda.py
```

将 [Qwen3-0.6B](https://www.modelscope.cn/models/Qwen/Qwen3-0.6B) 下载到 `./models/Qwen3-0.6B`。使用魔搭命令行时，运行以下命令。

```bash
python -m pip install modelscope
modelscope download --model Qwen/Qwen3-0.6B --local_dir ./models/Qwen3-0.6B
python -u baseline.py
```

`baseline.py` 验证带缓存和不带缓存的手写 greedy 生成结果，两组输出都按 token ID 与 Transformers 对照。

## 首次本机测量

GTX 1650 Ti 4 GB，FP16，单请求，输入 5 token，生成 16 token。预热后在同一进程记录一次生成耗时。

| 项目 | 耗时 |
| --- | ---: |
| 加载 tokenizer 和模型并搬到 GPU | 9.502 s |
| 无缓存生成 | 1.289 s |
| 动态 KV Cache 生成 | 0.999 s |

这次单请求运行的生成耗时降低约 22.5%，两种路径的输出 token ID 都与 Transformers 一致。

## 验证分页 KV

```bash
python -m unittest -v test_block_manager test_paged_kv_cache test_paged_attention
python -u check_qwen3_paged.py
```

八项单元测试覆盖块分配、回收、CPU 和 CUDA 跨块读写、越界写入，以及分页与连续存储的 attention 对照。attention 测试检查整段 prefill、分块输入和单 token decode 的因果 mask。

真实模型验证使用同一份 Qwen3-0.6B 权重，对照 Transformers 动态 KV Cache 和本项目分页 KV。GTX 1650 Ti FP16 下，5 个输入 token 生成的 16 个 token ID 全部一致。这个验证脚本运行一条无 padding 的请求，通过块表读取 K、V 后调用 PyTorch SDPA。

## 验证连续批处理

```bash
python -m unittest -v
python -u check_qwen3_batch.py
```

调度器按轮接纳请求，默认在入批时预留 KV 块，并在请求达到生成上限或遇到 EOS 后释放资源。执行器逐请求处理 prefill，将同轮的单 token decode 输入合并后调用一次 Qwen3 forward。每层 attention 仍按请求读取自己的分页 KV，再调用 PyTorch SDPA。

在 GTX 1650 Ti FP16 上，A 和 B 以 `(2, 1)` 一起进入 decode forward。B 完成后，C 加入，随后与仍在运行的 A 共同 decode。三条请求都与各自的单请求参考结果逐 token 一致。

## 运行 Engine 示例

```bash
python -u demo_engine.py
```

示例加载一次 Qwen3-0.6B。通过 `Engine.submit()` 提交 A，调用 `Engine.step()` 生成首 token 后再提交 B。日志中 `shape=(2, 1)` 表示两条请求各输入一个 token，一起执行一次 decode。脚本最后逐 token 检查两条输出与各自的单请求参考一致。

## 验证每轮 token 预算和按需 KV 分配

```bash
python -u check_qwen3_batch.py --max-batch-tokens 4
python -u check_qwen3_batch.py --max-batch-tokens 4 --kv-on-demand
```

两次运行都采用连续批，并发上限为 2，每轮最多处理 4 个输入 token。日志中的 `Scheduled input tokens` 是本轮各次 forward 的输入 token 总数，`KV blocks for` 是分配给对应请求的块数。

提前预留和按需分配使用相同的 forward 形状及请求位置，两组都出现 A 和 B 以 `(2, 1)` 一起 decode。第 2 轮中，A 和 B 在提前预留模式下各占 3 块，在按需模式下分别占 2 块和 1 块。按需模式在入批时检查各请求最大块数之和，在每轮 forward 前再分配本轮需要的块。两组的 KV 池均为 8 块，三条请求的输出与各自的单请求参考逐 token 一致。

## 复现性能对照

以下结果来自 GTX 1650 Ti 4 GB 上的 Qwen3-0.6B FP16。每次运行都检查输出 token ID 与单请求参考一致。TTFT 是从提交请求到首 token 的时间，ITL 是同一请求相邻输出 token 之间的时间。

### 固定批与连续批

```bash
python -u check_qwen3_batch.py --benchmark
```

每组预热一次，取六次正式运行的中位数。

| 指标 | 固定批 | 连续批 |
| --- | ---: | ---: |
| 后到请求 C 的排队时间 | 276.729 ms | 0.018 ms |
| C 的 TTFT | 349.964 ms | 73.930 ms |
| 整体输出吞吐 | 15.06 token/s | 17.03 token/s |

### 整段 prefill 与分块 prefill

```bash
python -u check_qwen3_batch.py --prefill-benchmark
```

两组都用连续批。A 生成两个 token 后，提交带有 808 个 prompt token 的 B。每组预热一次，取四次正式运行的中位数。

| 指标 | 整段 prefill | 128-token 分块 |
| --- | ---: | ---: |
| B 到来前后 A 的相邻 token 间隔 | 4141.36 ms | 946.53 ms |
| A 的最大 ITL | 4141.36 ms | 1000.38 ms |
| B 的 TTFT | 4024.69 ms | 5788.91 ms |

### 每轮 token 预算对照

```bash
python -u check_qwen3_batch.py --prefill-benchmark --token-budgets 64 128
```

沿用相同的长短请求及到达顺序。两组都启用连续批，单请求分块上限固定为 128，只调整每轮总输入 token 预算。每组预热一次，取四次正式运行的中位数。

| 指标 | 预算 128 | 预算 64 |
| --- | ---: | ---: |
| B 到来前后 A 的相邻 token 间隔 | 384.40 ms | 236.73 ms |
| A 的最大 ITL | 419.86 ms | 267.71 ms |
| B 的 TTFT | 2620.60 ms | 3215.61 ms |
| 整体输出吞吐 | 5.89 token/s | 5.43 token/s |

预算为 64 时，A 的 decode 占 1 个输入 token，B 同轮最多处理剩下的 63 个。B 的 prefill 块更短，A 的发 token 停顿随之缩短。在这组负载中，B 的首 token 等待更长，整体吞吐也下降。

## 项目路线

- [x] FP16 CUDA 验证、greedy 基线和动态 KV Cache
- [x] 分页 KV 块分配与张量读写
- [x] 将分页 KV 接入 attention 和 Qwen3
- [x] 连续批处理（动态入批、KV 回收与批量 decode）
- [x] 固定批处理与连续批处理的压测对照
- [x] Chunked Prefill 与延迟对照
- [x] 每轮输入 token 预算与延迟、吞吐对照
- [x] 按需分配 KV 块与并发容量检查
