# 歌声合成与人声分离依赖

工作室的高音增强版采用 DDSP-SVC 6.3。旧版歌声与 AI 和声使用 RVC v2 网络。人声分离单独运行，使用已有分轨时可跳过。模型安装方法见 [使用说明](../README.md)。

以下仅保留了本地推理必要的网络定义。权重独立存放，代码许可与权重的使用条件分别适用。

| 目录 | 代码来源与改动 | 许可 |
| --- | --- | --- |
| [ddsp_svc](ddsp_svc/) | [DDSP-SVC 6.3](https://github.com/yxlllc/DDSP-SVC/tree/6.3) 的控制网络、频谱细化和 PC-NSF-HiFiGAN 推理代码。权重单独获取，详见[说明](ddsp_svc/README.md) | [MIT](ddsp_svc/LICENSE) |
| rvc | [RVC-Project](https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI/tree/81eed5e8f68b6bed1789f682fe78cdd324495afc/infer) 的 module 与 rmvpe.py。调整包路径和设备选择，使用显式 weights_only，去掉 CUDA Graph 和示例入口。 | [MIT](rvc/LICENSE) |
| roformer | [audio-separator 0.49.1](https://pypi.org/project/audio-separator/0.49.1/) 的 uvr_lib_v5/roformer 和 device_utils.py。改为相对导入，直接由 FFT 长度计算单边频点数。 | [MIT](roformer/LICENSE) |
| ugamii-vocal-ensemble | [Ugamii 七模型融合](https://github.com/ugamii/ugamii-vocal-ensemble/tree/0d97044f42a43399af9ad942e614459dea04d317) 的固定版本。权重和配置通过 `training.sep_fetch` 单独获取。 | [MIT](ugamii-vocal-ensemble/LICENSE) |

处理流程、分轨拼接、音高策略、检索、混音和界面见项目根目录及 cover 目录。
