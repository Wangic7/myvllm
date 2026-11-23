# myvllm

一个用于理解 LLM 推理引擎的单卡 Python 项目。当前使用 Qwen3-0.6B，已完成 CUDA 验证、手写 greedy 生成循环，以及动态 KV Cache 对照。基线生成通过 Transformers 管理并传递动态缓存。自研分页 KV 已接入 Qwen3 attention，单请求生成和 Transformers 的动态缓存路径完成逐 token 对照。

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

这次运行的生成耗时降低约 22.5%。两种路径的全部输出 token ID 都与 Transformers 一致。这是单次、小负载测量，后续扩展请求长度与并发后会补充可复现的统计。

## 验证分页 KV

```bash
python -m unittest -v test_block_manager test_paged_kv_cache test_paged_attention
python -u check_qwen3_paged.py
```

八项单元测试覆盖块分配、回收、CPU 和 CUDA 跨块读写、越界写入，以及分页与连续存储的 attention 对照。attention 测试检查整段 prefill、分块输入和单 token decode 的因果 mask。

真实模型验证使用同一份 Qwen3-0.6B 权重，对照 Transformers 动态 KV Cache 和本项目分页 KV。GTX 1650 Ti FP16 下，5 个输入 token 生成的 16 个 token ID 全部一致。当前 runner 处理一条无 padding 的请求，通过块表读取 K、V 后调用 PyTorch SDPA。

## 验证连续批处理

```bash
python -m unittest -v
python -u check_qwen3_batch.py
```

调度器按轮接纳请求、预留 KV 块，并在请求达到生成上限或遇到 EOS 后释放资源。执行器逐请求处理 prefill，将同轮的单 token decode 输入合并后调用一次 Qwen3 forward。每层 attention 仍按请求读取自己的分页 KV，再调用 PyTorch SDPA。

在 GTX 1650 Ti FP16 上，A 和 B 以 `(2, 1)` 一起进入 decode forward。B 完成后，C 加入，随后与仍在运行的 A 共同 decode。三条请求都与各自的单请求参考结果逐 token 一致。

## 项目路线

- [x] FP16 CUDA 验证、greedy 基线和动态 KV Cache
- [x] 分页 KV 块分配与张量读写
- [x] 将分页 KV 接入 attention 和 Qwen3
- [x] 连续批处理（动态入批、KV 回收与批量 decode）
- [ ] 固定批处理与连续批处理的压测对照
- [ ] Chunked Prefill 与延迟对照
