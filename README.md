# 小灯爱唱歌v1

**X 版人声 · J 分声部移调 · K 整曲混音**

在 Windows 本机完成歌曲分离、RVC v2 歌声转换和混音。可以从一首完整的歌开始，也可以直接提供对齐的导唱和伴奏。工作室支持片段试听、导出分轨和复用历史设置。

| 环节 | 默认方案 | 可选操作 |
| --- | --- | --- |
| 人声分离 | Ugamii 七模型融合 → anvuew 主唱提取 → Sucial V2 去混响 | 选择七模型模式后，可独立切换后两步。有分轨时可跳过分离 |
| 人声合成 | X 在 W 的气流解码器上学习气声与实声的比例 | 在「模型归档」里切回 W，比对吸气、轻高音和换声 |
| 伴奏 | J 分声部移调 | 按最近的等价音程移调，或在命令行指定同半音数 |
| 混音 | K 整曲融合 | 可切换 H，单独调节人声增益和混响。实际使用的本机插件见作品记录 |

[版本与实测记录](CHANGELOG.md) · [完整分离安装与排查](完整分离安装.md) · [第三方源码与许可](vendor/README.md)

## 在原电脑上使用

双击 **小灯爱唱歌v1.bat**，导入歌曲，定位到想听的地方，点「试听 20 秒」。新任务默认升 5 个半音。选择 X 后可以切换到 W，保持其他设置一致。点「重置」可恢复默认设置。

生成结果保存在 `输出`。先听 `05` 干声，再听成品，可以区分合成和混音带来的变化。新任务会复用匹配的分轨缓存。输入歌曲、训练素材、试听成品和权重保存在本机。

## 从 GitHub 恢复

仓库提供程序、界面、训练和评测代码、测试及说明。**运行 X 或 W 还需要单独保存的本机音色包**，其中有共用的 G 主干、真人检索索引、W 气流解码器、X 融合器和校验记录。通用模型可由安装脚本下载。仓库和音色包均不含训练集、完整续训断点、历史整曲或商业插件。

1. 在 Windows x64 上安装 64 位 Python 3.12 和支持 soxr、rubberband 的 FFmpeg，将两者加入 PATH。在项目根目录运行 `setup.bat`。脚本创建虚拟环境，安装 PyTorch 2.9.1 的 CUDA 12.8 构建及依赖，下载公共模型。首次安装需要联网。
2. 将私下保管的音色包放在项目目录的上一级。在 PowerShell 运行以下命令。恢复只补齐缺少的文件，遇到不同内容会停止。

```powershell
$py = ".\.venv\Scripts\python.exe"
& $py voicepack.py --restore "..\小灯爱唱歌v1-本机音色包.zip"
& $py voicepack.py --check
& $py assets.py --check
```

3. 双击 `小灯爱唱歌v1.bat` 启动网页工作室，或用 `桌面版.bat` 启动桌面界面。安装齐全后，处理本地音频可离线进行。

已有完整音色的机器可运行 `python voicepack.py --export "..\小灯爱唱歌v1-本机音色包.zip"` 新建备份。请将它单独保存在可信位置。没有本机音色包时，命令行支持通过 `--model` 和 `--index` 指定其他可信的 RVC v2 F0 音色。

## 命令行示例

下列路径用自己的音频替换。第一条复现整曲对照用的升调方式，人声和伴奏均升 7 个半音。省略 `--literal-backing` 时，J 对伴奏选择等价的降 5 个半音。第二条以现有分轨生成 W 版。第三条只用 CPU 转换清唱。

```powershell
$py = ".\.venv\Scripts\python.exe"
& $py sing.py ".\输入\歌曲.wav" --voice stage15 --pitch 7 --literal-backing --auto-guide --lift --dual-compress --room 0.08
& $py sing.py ".\输入\导唱.wav" --backing ".\输入\伴奏.wav" --voice stage14 --pitch 7 --literal-backing --lift
& $py -m training.blend15_convert ".\输入\导唱.wav" ".\干声-X.wav" --shift 7
```

只做干声转换时，安装 Python 依赖后可用 `python assets.py --only voice` 获取 HuBERT 和 RMVPE，再恢复音色包。此路径无需下载分离模型。干声命令要求输出为新文件。

## 开发与验证

- `cover/v1_infer.py` 校验 X、W 的依赖并将气流与周期声源接入声码器。G 主干使用固定的 52% 检索和内置乐句控制。
- `cover/air14_dual.py` 和 `cover/blend15.py` 分别实现气流解码及学习融合。模型记录绑定部分源码的原始字节，Git 已禁用自动换行转换。
- `sing.py` 提供命令行渲染，`webstudio.py` 和 `studio/` 提供本机工作室，`gui.py` 提供桌面入口。
- `training/` 包含各阶段的训练、选轮和听测脚本。部分实验需要对应的本机数据、历史模型和缓存。恢复推理时无需重跑训练。

以下回归测试可在安装 Python 依赖后、恢复音色包前运行。

```powershell
& ".\.venv\Scripts\python.exe" -m pytest -q tests/test_voicepack.py tests/test_air14.py tests/test_air14_metrics.py tests/test_blend15.py tests/test_blend15_metrics.py tests/test_webstudio.py tests/test_studio.py tests/test_arch_addons.py tests/test_candidate11.py tests/test_full_separation.py
```

请只使用有授权的音频与音色。第三方模型、插件和代码各自遵循原作者的许可条件。
