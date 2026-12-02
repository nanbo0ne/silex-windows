# 给能操作本机终端的部署助手

将下方整段交给部署助手，再把 `<权重目录>` 和 `<Silex 仓库目录>` 换成自己的路径。

> 请在我的 Windows 11 x64 电脑部署 Silex。仓库在 `<Silex 仓库目录>`，完整官方 DeepSeek V4 Flash Safetensors 在 `<权重目录>`。目标硬件是单张 RTX PRO 6000 Blackwell Workstation Edition 96 GB 专用显存和至少 64 GB RAM。
>
> 先读取仓库的 README、Windows 部署手册和固定版本清单。读取权重配置、分片索引和版本清单，识别是 Flash Preview 还是 0731。先列出需要下载的运行时、缺少的权重、目标盘剩余空间和预计缓存大小。保留现有权重和可用的部署目录。
>
> 在仓库自己的 Windows 环境安装锁定的 Python、CUDA 组件和 MoET 依赖。验证安装包和源码补丁的哈希。用 `checkpoint.py register` 校验本机权重，用 `checkpoint.py build` 生成 W2 2-bit planes 和 FP4 后备，用 `checkpoint.py verify` 确认缓存完整。首轮建缓存从 8K、MTP 0 开始，监听它的日志直到完成。
>
> 先用回环接口请求一条短对话，检查 SSE 的结束原因和 token 用量。Preview 的 20 万预设以 208,192 总窗口、1,056 MiB KV、512 预填充和 MTP 2 验证，百万档以 1,048,576 总窗口、4,416 MiB KV、512 预填充和 MTP 0 验证。0731 先以 MTP 0 验证小窗口，再逐步拉长。通过可复现输入找到开头、中间、结尾的标记，并记录预填充和生成速度、专用显存、RAM、温度。客户端没有给输出限制时，让输出使用实际剩余上下文。
>
> Windows 显存不足时先减少额外显存占用和核对真实 KV 预算。保留温度和系统内存的保护。让模型先用 GPU 常驻路径。遇到启动失败，按真实日志明确报告，说明哪项测试已经完成。当前任务只需要部署我已下载的权重。
