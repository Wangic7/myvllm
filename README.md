# myvllm

一个用于理解 LLM 推理引擎的单卡 Python 项目。当前使用 Qwen3-0.6B，已完成 CUDA 验证、手写 greedy 生成循环，以及动态 KV Cache 对照。缓存张量目前由 Transformers 管理，生成循环负责在每一步传递缓存。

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

## 项目路线

- [x] FP16 CUDA 验证、greedy 基线和动态 KV Cache
- [ ] 分页 KV Cache
- [ ] 连续批处理和压测
- [ ] Chunked Prefill 与延迟对照
