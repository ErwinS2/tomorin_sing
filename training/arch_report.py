"""Paired summary of the two 43-song RVC experiments. No browser votes are read."""
from __future__ import annotations

import json
from urllib.parse import quote
import numpy as np
import soundfile as sf
from assets import ARCH_ONE, ARCH_TWO, ROOT, digest

RECORDS = ROOT / "训练记录"


def read(path):
    return json.loads(path.read_text("utf8"))


def interval(delta):
    values = np.asarray(delta, dtype="d")
    rng = np.random.default_rng(20261217)
    sample = rng.integers(len(values), size=(10000, len(values)))
    low, high = np.quantile(values[sample].mean(axis=1), [.025,.975])
    return f"{values.mean():+.4f} [{low:+.4f}, {high:+.4f}]"


def pitch_cell(scores, k):
    diff = scores["pairs"][k+"-A"]
    lo, hi = diff["ci"]
    return f"{diff['mean']:+.3f} [{lo:+.3f}, {hi:+.3f}]"


def contrast(folder, row):
    """Locate 2 s with large inter-version differences after RMS matching the mixes."""
    traces = []
    for k in "ABCD":
        sha = row["hashes"][k]
        path = folder/"audio"/row["source"][:16]/(sha[:16]+".wav")
        if digest(path) != sha:
            raise ValueError("WAV 文件与记录不符")
        wave, sr = sf.read(path, dtype="float32")
        trace = wave.mean(axis=1)
        traces.append(trace/np.sqrt(np.mean(trace**2)))
    x = np.stack(traces)
    scores = np.var(x, axis=0).reshape(-1, sr//4).mean(axis=1)
    index = int(np.argmax(np.convolve(scores, np.ones(8), mode="valid")))
    return index/4


def compare(folder, name, round_id, ref):
    stats = read(folder/"统计.json")
    data = read(folder/"实测.json")
    if len(data) != 43 or {r["source"] for r in data} != ref.keys():
        raise ValueError("曲单不一致")
    for r in data:
        previous = ref[r["source"]]
        if any(r[k] != previous[k] for k in ("title","artist","start","pcm_sha256","guide",
                                             "duration","collection","pitch","rate","room")):
            raise ValueError("与上轮导唱或选段不符")
    songs = [r for r in data if r["collection"] != "开发"]
    g = stats["groups"]["evaluation"]
    if g["n"] != len(songs) or len(songs) != 39:
        raise ValueError("对照组数量异常")
    url = "http://127.0.0.1:17862/compare?set=arch"+str(round_id)
    lines = [f"## [{name}]({url})", "",
             f"[离线播放器]({folder.name}/盲听.html) · [独立对照与开发曲的绝对值]({folder.name}/验收.md) · [逐曲明细]({folder.name}/实测.json)",
             "", "推荐先听下列几处。时间从 16 秒片段开头计算，按四版混音等均方根归一后，找出波形差异最大的两秒。它只用于定位，听感优劣需要你来判断。", ""]
    for r in data:
        if r["title"] in {"搁浅", "可惜没如果", "修炼爱情", "安静", "光年之外"}:
            pos = contrast(folder, r)
            lines.append(f"- [《{r['title']}》]({url}&song={quote(r['title'])}) {pos:g}–{pos+2:g} 秒，{r['focus']}")
    lines += ["", f"本组基线为**{stats['labels']['A']}**。下表列出各方案减去同曲基线的平均差，方括号内是 95% 区间。",
              "", "| 方案 | 全音域命中率变化（百分点） | 最高一成音域变化（百分点） | 声纹余弦变化 |",
              "|---|---:|---:|---:|"]
    for k in "BCD":
        speaker = interval([r["speaker"][k]-r["speaker"]["A"] for r in songs])
        all_pitch = pitch_cell(g["pitch"]["all"], k)
        upper = pitch_cell(g["pitch"]["upper_decile"], k)
        lines.append(f"| {stats['labels'][k]} | {all_pitch} | {upper} | {speaker} |")
    if round_id == 1:
        lines += ["", "这一组的三个全音域差值区间都跨过零。音高与能量合用的声纹余弦比等步数基线高 0.0082，"
                  "从 0.6953 到 0.7035，仍低于另一组原 20+2 的 0.7103。不能据此判断新架构已胜过旧权重。"]
        lines += ["", "四版从同一个校准断点再训练两轮，每版 164 步。数据、取段、随机种子、训练损失和主干学习率相同。"
                  "连续音高和清浊标记共用一个分支，相对能量用另一分支。两个分支都接在先验编码器的内容和离散音高相加之后。"
                  "能量参照为 510 毫秒局部均方根，静音处设有下限。新增参数学习率为主干的 10 倍。"
                  "原第 20+2 轮没有完整断点，重放时 457 个推理张量中有 456 个出现差异。"
                  "用存档权重覆盖后 457 个全部匹配，判别器、后验编码器和随机状态来自重放，四版统一清空优化器动量。"
                  "初始化检查中，三个新架构都逐点复现了原模型生成的 106,400 个采样点。"]
    else:
        exact = lambda field: sum(r[field]["A"] == ref[r["source"]][field]["tune"] for r in data)
        lines += ["", f"与上一轮同集微调逐曲复核，音准记录一致 {exact('praat')}/43，声纹数值一致 {exact('speaker')}/43，"
                  f"混音 WAV 校验值一致 {exact('hashes')}/43。各组独立匹配峰值和响度，整组共同衰减也会改变 WAV 校验值。",
                  "", "三项实验分别冻结同一个 20+2 模型，每项训练 164 步。训练时三个分支分开计算损失，生成时各自只加载一项。",
                  "", "- **HuBERT 三层融合**用 1,536 个参数融合第 6、9、12 层。训练时对原始末层特征做融合，推理时对检索后的末层做融合。"
                  "训练与推理存在输入差异，后续值得单独比较训练时也使用检索混合的版本。",
                  "- **检索一致性校正**用 24,576 个参数学习从检索混合特征恢复原始内容的先验分布。"
                  "近邻排除了同一 BV 的所有分段，核对了 193,712 个近邻。不同 BV 仍可能有重复上传。",
                  "- **周期与噪声门控**用 12 个参数，根据清浊、音高和相邻帧变化分别控制 NSF 周期激励和噪声增益。"
                  "这一步只改激励信号，保留既有解码器。建议特别听弱起、换气和长音收尾。"]
        for r in data:
            old = ref[r["source"]]
            if r["hashes"]["A"] == old["hashes"]["tune"]:
                continue
            p = ROOT/"输出"/"重训对照升5"/(r["artist"]+" - "+r["title"])/"tune.wav"
            q = folder/"audio"/r["source"][:16]/(r["hashes"]["A"][:16]+".wav")
            if digest(p) != old["hashes"]["tune"] or digest(q) != r["hashes"]["A"]:
                raise ValueError("基线音频与历史摘要不符")
            x, y = (sf.read(path)[0].ravel() for path in (q, p))
            gain = (x @ y) / (y @ y)
            residual = np.linalg.norm(x-gain*y)/np.linalg.norm(x)
            lines += ["", f"《{r['title']}》的基线混音较上轮变化 {20*np.log10(gain):+.3f} dB。"
                      f"对齐整体增益后的相对波形误差为 {residual:.2g}，本轮同曲四版仍等响。"]
        wins, ties, losses = g["pitch"]["all"]["pairs"]["D-A"]["counts"]
        lines += ["", f"门控版的全音域命中率在 {wins} 首中提高、{ties} 首持平、{losses} 首降低。"
                  "有声帧漏检率从 4.85% 降至 4.50%，同期声纹余弦从 0.7103 降到 0.7055。"
                  "下一步建议把周期增益和噪声增益拆开验证。可比较原始、仅周期、仅噪声和两路同时开启四版，"
                  "优先确认气声和尾音有没有变得生硬。"]
    return lines


def main():
    ref = {r["source"]:r for r in read(RECORDS/"重训对照升5"/"实测.json")}
    lines = ["# tomorin_sing · 五项 RVC v2 架构实验", "",
             "两组各 43 首，每首四版，合计 344 条混音。组内顺序按歌打乱，网页的 A–D 每首都可能不同。"
             "工作室仍默认联合精训第 20 轮。网页和离线页的投票各自保存，本报告没有使用个人投票。",
             "", "《安静》《搁浅》《可惜没如果》《茜》只用于开发检查，其余 39 首按曲等权。相同导唱和伴奏直接升 5 个半音，"
             "检索率 52%，混响 8%，每首 16 秒。音准在干声上测量，误差不超过 50 音分计为命中，漏检计入未命中。"
             "同一首歌的不同版本配对，用整首歌为单位重采样 10,000 次。区间只描述这批歌曲，未控制多重比较，也没有覆盖多次训练的随机波动。"
             "声纹参考与训练数据部分重合，声纹分数只作相对参考。", ""]
    lines += compare(RECORDS/ARCH_ONE, "架构一 · 音高、清浊与相对能量", 1, ref)
    lines += [""] + compare(RECORDS/ARCH_TWO, "架构二 · 多层特征、检索校正与声源", 2, ref)
    lines += ["", "两组使用不同的基线。组一回答新增条件在同等继续训练时有没有帮助，组二回答单独加上一个模块能否改进原版 20+2。"
              "盲听请优先比较同组内的版本。", ""]
    path = RECORDS/"五项架构实验.md"
    path.with_suffix(".tmp").write_text("\n".join(lines), encoding="utf8")
    path.with_suffix(".tmp").replace(path)
    print(path)


if __name__ == "__main__":
    main()
