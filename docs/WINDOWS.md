# Windows 部署手册

## 权重与磁盘

- 输入是官方完整 MXFP4/FP8 Safetensors，包括索引、全部分片、配置和 tokenizer。使用本仓库版本清单锁定同一快照。
- Preview 权重分片共 46 个，合计约 148.7 GiB。实测 FP4 包 132 GiB，43 层 W2 planes 约 201.6 GiB。运行时和编译缓存也需要空间，首次处理前留出至少 35 GiB 的额外余量。权重已在另一盘时，转换仍把派生数据写进仓库所在的 NTFS SSD。
- 0731 的 DSpark 草稿权重与首发 MTP 结构有差异。使用自己的官方固定版本和缓存身份，从关闭 MTP、短上下文、单并发开始。用同一个目录混装两批 Safetensors 会在校验阶段失败。
- 64 GB 是这套配置测试过的系统内存档位，转档期间须保持足够可用内存。先判断资源占用，再决定是否关闭无关进程。模型和派生缓存的主要空间开销在 SSD，常驻模型和 KV 的主要空间开销在专用显存。

如果还没有权重，可以用 Hugging Face CLI 下载固定快照。以下两行只执行需要的那一条。

```powershell
hf download deepseek-ai/DeepSeek-V4-Flash --revision 60d8d70770c6776ff598c94bb586a859a38244f1 --local-dir 'D:\Models\DeepSeek-V4-Flash'
hf download deepseek-ai/DeepSeek-V4-Flash-0731 --revision 7872f01b1d1fe23eabc4c98b48bffcef5a386062 --local-dir 'D:\Models\DeepSeek-V4-Flash-0731'
```

## 从原始权重生成缓存

1. 在支持 CUDA 13.2 的 Windows NVIDIA 驱动下安装 MSVC C++ Build Tools 和 Windows SDK。仅用当前目录下的 Python 和依赖，避免污染别的环境。
2. `bootstrap.py` 读取 `locks/runtime-assets.json`，下载并校验便携 Python、PyTorch、Windows vLLM、FlashInfer、DeepGEMM、CUDA Windows 组件和 SM120 cubin。辅助 Python 包按 `locks/*.txt` 装到隔离目录。经网络中转下载时也要按同一锁文件验 SHA-256。已有大文件可预放 `downloads/`，用 `--preloaded-assets` 核对。
3. 安装器用哈希确认 wheel 内原文件和已发布 Windows 源码改动，随后覆盖改动的文件。源码集中在 `engine-overlay/`。这个过程涉及 Windows CUDA 驱动接口、缓冲式文件读取、逐层加载、NVRTC、CUDA Graph、FP8 KV 预算及专家输出统计。
4. `checkpoint.py register` 只能读取模型快照，核对分片大小及全部发布摘要，记录本机路径和模型内容身份。可通过改注册版本切换模型，切换后重新启动面板。
5. `checkpoint.py build` 用小上下文和 MTP 0 启动本机引擎，按层生成 W2 planes 和 FP4 后备。该步骤会长时间读写 SSD 和运行 GPU。等引擎可用后再等缓存写入完成。 `checkpoint.py verify` 检查层数、文件大小、缓存身份及后续变更。下一次面板加载按只读缓存流程运行。
6. 先发短请求，确认能产生正文并拿到结束原因。之后用 `context_acceptance.py stable` 测 20 万档。百万可用 `context_acceptance.py million-final 1048576 4416 0 512 --final-only`。两档均需实际收到 API 返回的 `usage`。

如需查看分段测速，可运行 `python tools/benchmark_context.py --help`。跑测试时让其他本机应用使用原来的配置，测试启动器会占用自己的回环端口。正式面板和测试引擎共用本目录的运行锁。

## 常见问题

| 现象 | 查哪里 |
|---|---|
| 启动提示 W2 或 FP4 不完整 | 检查是不是首次建档、是否选错 checkpoint、NTFS SSD 是否有足够空间。缓存身份不同需要重新生成。 |
| 预检通过，长窗口启动仍失败 | 查引擎日志中的实际 FP8 KV、CUDA 空闲和所需缓存字节。显存预算百分比只是一个输入。 |
| 生成提前停止 | SSE 有 `finish_reason=length` 时查看本地输出上限、客户端发送的上限和总上下文。HTTP 503 需查看 `error.type`。 |
| 桌面显存变化 | 低余量告警优先。连续显存低于 512 MiB 才暂缓新请求，恢复到至少 768 MiB 后继续。当前任务继续运行。硬性温度和系统内存限制仍有效。 |
| 0731 提示 MTP 不兼容 | 使用 MTP 0 从小窗口跑通。DSpark 有自己的配置和验证路径。0731 的完整 Windows 性能需要实际验证。 |

上游依赖地址见 [运行时清单](../locks/runtime-assets.json)。本机的绝对路径、模型缓存和测试日志由 `.gitignore` 隔离。
