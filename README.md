# tomorin_sing

**v1.2 · 本地歌声转换与翻唱工作室 · RVC v2 · Windows x64**

导入歌曲，分离主唱与和声，转换音色，再与伴奏混成完整作品。已有对齐的导唱和伴奏时，可以跳过分离。工作室默认使用**全音域增强版**，开启**本色力度**。建议先试听一段从轻声进入强唱的副歌，听元音中间的厚度、字头和换气。

[下载 v1.2 权重与检索索引](https://github.com/ErwinS2/tomorin_sing/releases/download/v1.2.0/tomorin_sing-v1.2.0-weights.zip) · [版本记录](CHANGELOG.md) · [完整分离安装](完整分离安装.md) · [本色力度实测](#训练与评测)

## 该选哪种模式

| 目标 | 工作室 | 命令行 |
| --- | --- | --- |
| 高音稳定，保留中低音厚度和强弱变化 | 全音域增强版，开启本色力度 | `--voice range --body-dynamics` |
| 单独听本色力度的影响 | 全音域增强版，关闭本色力度 | `--voice range` |
| 沿用早期自适应气声 | 常规版 | `--voice regular`，兼容 `--voice adaptive` |

本色力度只作用于全音域增强版的主唱。开启双级压缩后，混音还会对持续元音做并行压缩和动态恢复。比较这两种处理时，保持音高、伴奏、混响和压缩设置一致。

[只转换清唱](#只转换清唱) · [整曲命令](#命令行配方) · [信号路径](#信号路径) · [检索率](#检索率) · [人声架构](#人声架构) · [伴奏与混音](#伴奏与混音)

## 快速开始

### 完整工作室

准备 64 位 Python 3.12，以及支持 `aresample`、`soxr` 和 `rubberband` 的 FFmpeg。将 `python`、`ffmpeg` 放入 PATH。下面的命令在 Windows PowerShell 中执行。

```powershell
git clone https://github.com/ErwinS2/tomorin_sing.git
Set-Location tomorin_sing
.\setup.bat
.\tomorin_sing.bat
```

安装脚本在项目内创建 `.venv`，安装 PyTorch 2.9.1 的 CUDA 12.8 构建及 Python 依赖，下载并校验 HuBERT、RMVPE、v1.2 音色包、分离模型和可选的 HDemucs 权重。首次安装需要联网。整套分离模型约 2.94 GiB，另需预留 Python、PyTorch、临时分轨和导出音频的空间。渲染本地文件时可以离线运行。没有可用 CUDA 设备时可选择 CPU，整曲分离会较慢。

1. 导入歌曲，定位到一段包含换气、弱字头或高音的副歌，点击「试听 20 秒」。
2. 新任务默认升 5 个半音。先听去混响导唱和 AI 干声，再决定是否调整调性、混响与人声音量。
3. 想听旧版音色时选择「常规版」。有独立分轨时可直接导入导唱和伴奏。
4. 导出整曲后，在 `输出` 下查看 24 位 WAV、分轨和 `处理记录.json`。记录包含实际音高、插件、回退原因及模型校验值。

网页工作室只监听本机回环地址。需要原生窗口时可运行 `桌面版.bat`。关闭浏览器标签页后，服务可能仍在运行，可用工作室的电源按钮退出。

### 只转换清唱

如果只需要转换清唱，可单独安装 CPU 环境。以下命令从仓库根目录执行，适用于尚未运行完整安装的新目录。已安装工作室时请先设置 `$py`，再运行最后两条转换命令。

```powershell
python -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.9.1 torchaudio==2.9.1
& $py -m pip install -r requirements.txt
& $py assets.py --only voice
& $py voicepack.py --download
& $py dry_vocal.py ".\导唱.wav" ".\干声-本色力度.wav" --voice range --body-dynamics --shift 7
& $py dry_vocal.py ".\导唱.wav" ".\干声-全音域.wav" --voice range --shift 7
```

换成自己的独唱文件，使用新的输出路径。两条命令都使用 CPU。原调填 `--shift 0`，截取片段可加 `--start 30 --duration 15`。为兼容早期脚本，`dry_vocal.py` 省略 `--voice` 时仍使用 `adaptive`。带伴奏的歌曲请用 `sing.py`。

### 权重与索引

[Release v1.2](https://github.com/ErwinS2/tomorin_sing/releases/tag/v1.2.0) 的独立权重包约 183.5 MiB。GitHub 的 Source code 压缩包只含源码。首次安装由 `setup.bat` 下载。旧版用户更新代码和依赖后，请运行 `.\.venv\Scripts\python.exe voicepack.py --download` 补齐文件。

| 压缩包内容 | 大小 | 用途 |
| --- | ---: | --- |
| `weights/singer.pth` | 53.14 MiB | 常规版歌声生成器，第 15 轮 |
| `weights/high-register.pth` | 53.19 MiB | 高音特化生成器，第 15 轮，也是全音域增强版的主干 |
| `weights/full-range.pt` | 345 KiB | 全音域适配器，在高音主干上改善中低音和发音细节 |
| `weights/airflow.pt` | 328 KiB | 独立气流解码器 |
| `weights/balance.pt` | 134 KiB | 调节气息与周期声比例 |
| `weights/voice.index` | 76.35 MiB | FAISS 索引，26,062 帧、每帧 768 维真人录音特征 |
| `metadata/*.json` | 10 份 | 模型配置、选轮、依赖和校验记录，含本色力度校准参数 `voice-dynamics.json` |

权重包 SHA-256 为 `721023e458c45c1196d3180120c349dcb33967242579148f39c45cc512066ca3`。离线恢复时，先将下载好的 ZIP 放到仓库根目录，然后执行以下命令。

```powershell
$py = ".\.venv\Scripts\python.exe"
& $py voicepack.py --restore ".\tomorin_sing-v1.2.0-weights.zip"
& $py voicepack.py --check
& $py assets.py --only voice --check
```

恢复程序核对清单和哈希，遇到冲突文件会停止。完整安装后可用 `& $py assets.py --check` 额外检查分离模型。受校验源码的换行符也会影响哈希。

请用配套代码加载整包。单独的 `.pth` 缺少气流、比例调节和音域适配等组件。FAISS 索引可能保留原录音的部分信息。发布包不含素材库、歌曲、训练切片、优化器状态或商业插件。

## 信号路径

```mermaid
flowchart TD
    song["完整歌曲"] --> separate["七模型人声分离"]
    separate --> lead["提取主唱并去混响"]
    separate --> harmony["可选 AI 和声转换"]
    song --> backing["按和声策略还原伴奏"]
    separate --> backing
    lead --> guide["导唱"]
    stems["已有独立分轨"] --> guide
    stems --> transpose
    guide --> content["HuBERT 内容编码"]
    guide --> pitch["RMVPE 基频与清浊"]
    guide --> detail["能量、周期性与发音细节"]
    content --> retrieve["真人特征检索与字头保护"]
    pitch --> retrieve
    retrieve --> singer["常规生成器或高音生成器与全音域适配器"]
    pitch --> singer
    detail --> singer
    singer --> air["独立气流解码与气实比例调节"]
    air --> vocal["主唱干声，可选本色力度"]
    backing --> transpose["原调或分声部移调"]
    vocal --> mix["整曲混音"]
    harmony --> mix
    transpose --> mix
    mix --> master["44.1 kHz 成品与分轨"]
```

完整分离先用 Ugamii 提取整个人声，再由 anvuew 提取主唱，最后用 Sucial V2 生成去混响导唱。保留原和声时，从原曲扣除去混响前的主唱。开启 AI 和声后，先检测能独立转换的和声，转换成功时改从原曲扣除整个人声，避免原和声叠加。

| 处理阶段 | 时间与频率尺度 | 代码 |
| --- | --- | --- |
| 内容、基频与分块 | 导唱重采样到 16 kHz。HuBERT 输出 768 维内容特征，约每 20 ms 一帧。RMVPE 每 10 ms 估计基频 | [voice.py](cover/voice.py) |
| 发音与声道 | 10 ms 发声状态，5 ms 局部声学细节。生成器内部采样率为 40 kHz | [歌声生成器](cover/stage11.py) · [发音细节](cover/articulated.py) |
| 气流与融合 | 40 ms 分析窗，10 ms 步长。气流解码和气实比例调节无需重复编码导唱 | [推理流程](cover/v1_infer.py) · [气流解码](cover/air14.py) · [比例调节](cover/blend15.py) |
| 输出与混音 | 人声转换至 44.1 kHz，与立体声伴奏对齐，按整曲控制响度与空间 | [sing.py](sing.py) · [whole.py](cover/whole.py) |

## 检索率

假设导唱正在唱一个长元音。HuBERT 把当前发音表示成一组数字，FAISS 从真人索引中找出距离最近的 8 帧。距离较近的帧权重更高。这 8 帧加权平均后，得到当前发音可以参考的目标特征。

```text
送入生成器的特征 = 导唱特征 + 有效检索率 × (邻居加权特征 − 导唱特征)
有效检索率 = 0.52 × 清浊系数 × 字头保护系数
```

| 片段 | 实际处理 |
| --- | --- |
| 稳定的有音高元音 | 两项系数都为 1 时，导唱特征占 48%，检索特征占 52% |
| 没有检出基频的帧 | 清浊系数为 0.28，检索占比先降至约 14.56% |
| 字头、起音或发音边界 | 再乘以 0.47 至 1 之间的平滑系数，起音后约 70 ms 内逐渐恢复 |

**检索率不等于音色相似度，也不代表混入了多少真人录音。** 提高它会让内容特征更靠近索引里的样本。如果邻居的元音很接近，音色可能更稳定。如果索引缺少对应的辅音、音区或气声，过强检索可能让字头变模糊。两种气声模式均使用训练与验收时的 52% 基准，让同一段录音的对照只反映气声处理的差异。

实现见 [8 邻居检索](cover/voice.py)、[字头衰减与恢复](cover/articulation.py) 和 [歌声推理](cover/infer11.py)。

## 人声架构

### 全音域增强版与本色力度

全音域增强版在高音生成器上加了一组音域适配器。适配器根据基频和邻近音符控制修正量，在极高音附近逐渐撤去修正，保留高音主干的输出。常规版沿用原有歌声生成器。两者共用气流解码器、比例调节网络和真人检索库。

本色力度在压缩前跟踪元音的强弱走向，按原有基频占比、音高稳定性和弱音位置调整长音电平。需要补偿时，复用合成声中相位一致的基频分量。二、三次谐波随整体电平变化，不单独提升。校准参数来自强弱唱对照，启用时无需再训练歌声生成器。

[音域适配](cover/range21_bank.py) · [本色力度与压缩后恢复](cover/voice_dynamics.py) · [和声](cover/harmony.py)

### 歌声生成器如何保留元音厚度和弱字头

歌声生成器和判别器从官方通用 RVC v2 底模重新训练，采样率为 40 kHz，使用基频条件。主干沿用内容编码、先验分布、流模型和声码器。新增分支学习音区、力度、发音类别和局部频谱修正。早期的咬字与共鸣模型只为稳定元音提供相对频谱参考。

| 原先容易听到的问题 | 主要改动 | 为什么这样处理 |
| --- | --- | --- |
| 漏掉轻声、气声和短辅音 | 将声音活动、基频置信度、周期性分开估计 | 没有稳定基频时仍可能有有效发音 |
| 有些元音偏薄，高区容易挤 | 音区连续插值，声道使用 13 个频率锚点，增加元音共鸣蒸馏 | 单独约束元音的相对频谱形状，减少整段增益带来的响度偏差 |
| 字头不清、擦音变钝 | 用弱监督估计元音、鼻音、闭塞释放、摩擦、塞擦、送气、呼吸与停顿 8 类声学状态 | 让 5 ms 的局部声学分支区分不同起音方式，这些类别并非歌词识别结果 |
| 高音字头短促刺耳 | 连续相位、声码器内部抗混叠、局部高频异常损失与有限衰减 | 仅压低缺乏支持的尖峰，在发音边界放松抑制，避免整字被压下去 |
| 乐句强弱过度跟随导唱 | 慢速乐句分支、独立力度与轻声区控制 | 用较长的上下文决定走向，另留快速路径处理局部变化 |
| 训练结果与实际推理有差距 | 先验路径特征匹配、跨曲真人检索、按发音事件采样 | 让模型在训练时接触更接近实际转换的条件，降低同源样本自匹配的影响 |

[主干定义](cover/stage07.py) · [咬字与声区](cover/stage11.py) · [训练入口](training/train11.py) · [损失函数](training/loss11.py) · [共鸣参考](training/resonance11.py)

### 基础气声如何模拟换气

早期版本在吸气和气声较多的地方容易出现细窄的电流声。降低整段高频会同时削弱发音细节。为此，两种气声模式都使用一个含 **82,010 个参数**的独立气流解码器。

1. 从原调导唱提取 18 维控制量，包括周期性、频谱平坦度、相对强度、频带分布和基频信息。
2. 估计换气、带音高气声和气实转换状态，预测 23 个频率锚点上的气流频谱包络。
3. 对整曲共享的随机噪声进行滤波，优先保留歌声生成器的谐波，在谐波之外逐渐替换非周期成分。相邻分块使用同一条噪声序列，避免接缝处重新起噪。
4. 在约 4 kHz 上下分别匹配能量。纯吸气、强擦音、短暂漏检基频的元音采用不同保护力度。

[气流解码器](cover/air14.py) · [能量匹配与融合](cover/air14_dual.py) · [气流解码器训练](training/air14_train.py)

### 自适应气声如何调节气息和实声

气声可以和音高同时存在。自适应气声模式沿用基础模式的纯换气路径，在有可靠周期证据时，每 10 ms 估计三个相对能量变化量。网络接收 27 维特征，使用 4 个带不同膨胀率的残差卷积块，共 **32,622 个参数**。

| 调节对象 | 网络输出上限 |
| --- | ---: |
| 较低频带的气流与周期能量比 | ±6 dB |
| 较高频带的气流与周期能量比 | ±5 dB |
| 基频谐波与第 2 至 6 次谐波的能量比 | ±4 dB |

这些上限约束的是**比例变化**。实现会把每对成分的相对变化换算为维持总功率的增益，再按可靠度缩小调整幅度，最终逐频点增益限制在 −6 至 +5 dB。无声、纯吸气和强擦音等区域沿用基础气声处理。轻高音不一定是假声，网络没有把所有高音自动划成假声。

训练时把真人录音与基础气声模式的同一句原调重建对齐，学习能量比例误差，以及 50 ms、130 ms 两个时间跨度上的变化。训练比例调节网络时冻结歌声生成器和气流解码器，检索库也保持不变。

[融合网络与保护条件](cover/blend15.py) · [比例调节网络训练与验证](training/blend15_train.py) · [CPU 干声入口](dry_vocal.py)

## 伴奏与混音

### 分声部移调

原调直接旁路。需要移调时，用 HDemucs 估计一次伴奏声部，从原始立体声中划分打击乐、低音、伴唱和其余音乐。打击乐尽量留在原调，低音和其余乐器分别处理。缺少 HDemucs 时回退到立体声瞬态保护，并在处理记录里注明。

默认取绝对值较小的等价音程。例如主唱升 7 个半音时，伴奏可降 5 个半音。手动升降 12 个半音时伴奏保持原调，手动升 12 个半音时 AI 和声也保持原调。若要让伴奏随指定半音数移调，使用 `--literal-backing`。

| 乐器移调 | `--pitch-engine` | 依赖 |
| --- | --- | --- |
| 默认 | `base` | Signalsmith Stretch 与 soxr 高精度重采样 |
| élastique e3 | `e3` | 需本机已授权的 FL Studio 24.2.2 及匹配的 `Sampler.flp` 模板。非默认安装位置可设置环境变量 `FL_STUDIO_ROOT` 指向安装目录 |
| R3 保留包络 | `r3f` | 需匹配校验值的 Rubber Band 4.0.0 动态库，放在 `models/backing/rubberband-4.0.0/rubberband.dll` |

[声部分配与移调](cover/parts.py) · [移调选择](cover/pitch_choices.py) · [R3 版本与校验](cover/pitch_r3.py)

### 整曲混音

同一套处理逻辑按每首歌的音频调整参数。人声先做动态均衡、齿音控制与轻度染色。混音按乐句调整主唱和伴奏的平衡，在伴奏中央声道按需减轻遮蔽，并根据发声活动控制延迟和混响返回。

- `--compress` 启用双级压缩。快压控制突出的瞬态，慢压稳定乐句。兼容旧参数 `--dual-compress`。
- 同时启用本色力度和压缩时，增加 4∶1 并行压缩，混入比例最高 21%。导唱的慢速包络用于定位持续强音，按压缩前后实测的相对衰减最多恢复 1.35 dB。字头和换气处减少介入。
- 支持 FabFilter Pro-Q 4、Pro-DS、Pro-C 2、Saturn 2，以及 ValhallaDelay、ValhallaVintageVerb、ValhallaPlate。商业插件需自行安装和授权。插件不可用时使用内置处理，最终混音可能有差异，请查看处理记录。

[整曲混音](cover/whole.py) · [人声处理](cover/vocal_mix.py) · [并行压缩](cover/power23_mix.py) · [插件宿主](cover/studio_plugins.py)

### 命令行配方

```powershell
$py = ".\.venv\Scripts\python.exe"

# 全音域增强版与本色力度，主唱升八度，伴奏与可独立转换的 AI 和声保持原调
& $py sing.py ".\歌曲.wav" --voice range --body-dynamics --compress --pitch 12 --quality full --auto-guide --lift --ai-harmony --room 0.08

# 使用对齐分轨，跳过歌曲分离，从第 30 秒起转换 15 秒
& $py sing.py ".\导唱.wav" --backing ".\伴奏.wav" --voice range --body-dynamics --compress --pitch 7 --start 30 --duration 15 --lift

# 常规版，七模型分离，保留原调
& $py sing.py ".\歌曲.wav" --quality seven --voice regular --pitch 0 --lift
```

整曲命令默认优先选择已安装的新版音色，自动判断音高。本色力度与压缩需显式开启。双轨输入需对齐起点，所选片段长度差不能超过 100 ms。

## 训练与评测

### v1.2 本色力度

与关闭本色力度的全音域增强版相比，两首歌均使用主唱直接升 12 个半音、原调伴奏和 52% 检索。先按整曲等响折算主唱，再在相同强弱元音窗口测量。H1 是基频分量，强弱差是强唱相对弱唱的总电平差。下表给出开启后的变化量，单位为 dB。

| 歌曲 | 干声强唱 H1 | 干声弱唱 H1 | 干声强弱差 | 压缩后强唱 H1 | 压缩后强弱差 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 黑色幽默 | +0.825 | +0.421 | +0.657 | +0.740 | +0.618 |
| 最长的电影 | +0.608 | +0.253 | +0.729 | +0.609 | +0.651 |

压缩后只测主唱直达声，排除伴奏、延迟和混响。两首都用于调参和复测，结果不能代表独立盲测或其他歌曲的表现。个别强音仍会变弱。

校准使用 5 个真人稳定元音窗口、1 对同音高强弱唱和 4 组真人与合成同元音对照。另从 Wilkins、Seetharaman、Wahl、Pardo（2018）的 [VocalSet 1.2](https://zenodo.org/records/1442513)（[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)）提取 290 条女声练习录音的相对变化，复核后使用 20 对，按歌手等权汇总。外部声线未写入检索库。

### 常规版与早期气声对照

| 阶段 | 数据与训练方法 | 发布的检查点 |
| --- | --- | --- |
| 歌声生成器 | 混合训练集共 253 段，含真人 174 段、AI 53 段、其他合成 26 段。检索库只收录真人特征。生成器与判别器从官方通用底模开始训练 | 第 15 轮，1,275 步 |
| 气流解码器 | 训练、验证、留出分别使用 157、22、4 段 | 第 36 轮 |
| 比例调节网络 | 使用 185 段、569.74 秒真人录音作为监督目标，22 段验证，4 段独立测试。共训练 42 轮 | 按验证损失选第 38 轮 |

**怎样读结果。** 在 4 段共 16.80 秒的独立原调测试中，双频带气流比例平均绝对误差由基础气声的 6.19 dB 降至自适应气声的 5.02 dB，谐波平衡误差从 4.49 降至 2.63 dB。只看带音气声时，比例误差从 5.14 降至 5.11 dB。唯一一段轻高音的这项误差反而从 3.95 升至 4.59 dB。独立测试只有两个录音来源，对高区假声的判断仍有明显局限。

另用《搁浅》《普通朋友》《浪漫血液》《黑色幽默》做升 7 半音的整曲干声对照，共分析 1,193 个候选窗口。两种模式的响度均匹配至 −16 LUFS。窄带异常候选从 10 处降至 6 处，弱字风险仍为 7 处。结果反映声学指标，不能替代听感盲测。混合组也不能单独证明 AI 素材的净收益。

[四曲明细与限制](CHANGELOG.md) · [字头和音准评分定义](docs/scoring-07.md) · [数据调度](training/data11.py) · [训练损失](training/loss11.py)

## 代码与复现

| 位置 | 用途 |
| --- | --- |
| [sing.py](sing.py) · [webstudio.py](webstudio.py) · [gui.py](gui.py) | 命令行、浏览器和原生桌面入口 |
| [cover/](cover/) | 分离、音高、检索、人声生成、移调与混音 |
| [training/](training/) | 各阶段训练、验证、选轮和干声工具。历史实验依赖对应数据、旧权重与缓存 |
| [voicepack.py](voicepack.py) · [assets.py](assets.py) | 音色包与通用依赖的下载和 SHA-256 校验 |
| [tests/](tests/) | 信号处理、工作室、模型结构与恢复测试 |

安装 Python 依赖后，可在不提供训练素材的情况下执行以下回归测试。

```powershell
& ".\.venv\Scripts\python.exe" -m pytest -q tests/test_voicepack.py tests/test_air14.py tests/test_air14_metrics.py tests/test_blend15.py tests/test_blend15_metrics.py tests/test_webstudio.py tests/test_studio.py tests/test_arch_addons.py tests/test_candidate11.py tests/test_full_separation.py
```

发布内容支持复用已训练的音色。完整重训需要自行准备有授权的数据，重建切片、标注、训练特征与数据清单。使用其他可信 RVC v2 F0 音色时，可在命令行通过 `--model` 和 `--index` 指定配套文件。

## 使用边界与致谢

本项目是非官方的歌声转换实验。请对输入音频、音色和生成结果使用自己有权使用的内容，并清晰标明 AI 合成。训练资料的再分发授权没有逐项核实，仓库未包含原始录音。项目没有为第三方素材、声音身份或商业用途提供授权。

感谢 RVC-Project、HuBERT、RMVPE、Ugamii、anvuew、Sucial、HDemucs 和相关开源工具。随仓库分发的第三方源码和许可证见 [vendor/README.md](vendor/README.md)。通用模型、插件和其他依赖分别遵循各自的使用条件。
