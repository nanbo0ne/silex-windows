# Silex · DeepSeek V4 Flash on Windows

针对单张 **NVIDIA RTX PRO 6000 Blackwell Workstation Edition（96 GB 显存）**、**至少 64 GB 系统内存**的 Windows 11 x64 工作站和个人电脑。使用原生 Windows 的 vLLM、MoET 2-bit 路由专家、GPU FP4 修正池和 DeepSeek FP8 KV，提供本机 Web 面板和 OpenAI 兼容 API。

| 权重版本 | 准备与启动状态 |
|---|---|
| [DeepSeek-V4-Flash Preview](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/tree/60d8d70770c6776ff598c94bb586a859a38244f1) | 本机原生 Windows 实测。20 万稳定档、百万实验档均完成流式推理。 |
| [DeepSeek-V4-Flash-0731](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash-0731/tree/7872f01b1d1fe23eabc4c98b48bffcef5a386062) | 提供完整 Safetensors 校验、独立缓存和启动流程，等待本机端到端验证。首次以 MTP 0 运行，DSpark 速度另测。 |

仓库包含加载器、面板、固定版本清单、实际 Windows 引擎源码改动、缓存生成程序、合成基准与部署提示词。依赖安装包从项目上游获取。权重、FP4 包、W2 planes、JIT 缓存与机器私有日志留在使用者本机。

## 复现

1. 准备 Windows 11、兼容 Blackwell 的 NVIDIA 驱动、Visual Studio 2022 Build Tools 的 C++ x64 工具和 Windows SDK，以及可运行 `py -3.12` 的 Python。实测显卡驱动为 **616.92**。参考硬件只有一张 NVIDIA GPU，主机内存实测约 63.4 GiB 可见。把仓库放在 NTFS SSD。
2. 保持官方完整 Safetensors 权重在本机。下载、目录检查和准确版本见 [Windows 部署手册](docs/WINDOWS.md)。首次生成 Preview 缓存约占 **334 GiB**，加上 **35 GiB** 的系统余量。原始权重同盘时，预留至少 **550 GiB** 较合适。维护两套 checkpoint 时，每套缓存分别占空间。
3. 从仓库根目录运行下列命令。换成自己的权重目录。第二行的 `preview` 可以换为 `0731`，同时指定 0731 的独立目录。

```powershell
py -3.12 bootstrap.py
.\python-nuget\tools\python.exe checkpoint.py register preview 'D:\Models\DeepSeek-V4-Flash'
.\python-nuget\tools\python.exe checkpoint.py build
.\python-nuget\tools\python.exe checkpoint.py verify
.\启动-MoET.cmd
```

点击「20 万稳定档」，再点「启动 / 应用并重载」。状态变为「可推理」后，Chatbox 等客户端可连接 `http://127.0.0.1:8154/v1`。点「获取模型」后使用实际列出的模型 ID，可选 `-none`、`-low`、`-high` 和 `-max`。面板默认输出上限留空，思考和正文共用当前请求的剩余上下文。客户端明确提交的上限优先，遇到 EOS 正常停止。

## 配置与实测

| 项 | 20 万稳定档 | 100 万实验档 |
|---|---:|---:|
| 总窗口（输入含模板、思考、正文） | 208,192 | 1,048,576 |
| FP8 KV 预算 | 1,056 MiB | 4,416 MiB |
| 预填充批次 | 512 | 512 |
| 模型显存预算 | 90.5% | 90.5% |
| MTP 深度（Preview） | 2 | 0 |
| 专家监控 | 开 | 关 |
| 实测输入 + 输出 | 200,000 + 256 | 1,048,320 + 256 |
| 首 token 等待 | 89.7 秒 | 581.2 秒 |
| 同一 4,096 输入 + 256 输出合成样本的解码 | 137.7 token/s | 60.7 token/s |

百万档从合成输入的首、中、尾找回三个标记，满窗解码约 **45.8 token/s**。两个配置的常驻 W2 与活跃 KV 在 GPU，FP4 修正池按需读取 SSD。速度受输入、MTP 接受率、温度以及桌面显存占用影响。完整结果、测试口径和遇到的问题见 [实测和经验](docs/BENCHMARKS.md)。

## 给部署助手

将 [部署提示词](docs/DEPLOYMENT-PROMPT.md) 发给能访问本机终端和这个仓库的助手。

## 上游

运行时使用 [SystemPanic/vllm-windows v0.24.0](https://github.com/SystemPanic/vllm-windows/releases/tag/v0.24.0) 和 [kacper-daftcode/vLLM-Moet 固定提交](https://github.com/kacper-daftcode/vLLM-Moet/commit/f5c8453c6bc46c538ac6b6b1d0616d64c9a4af6a)。上游引擎许可与声明在 [LICENSE](LICENSE) 和 [第三方声明](third_party/vLLM-Moet-NOTICE)。GPU 驱动、CUDA、PyTorch 和模型由对应项目各自发布。
