"""CPU-only regression report from the existing controlled takes. No model inference."""
import numpy as np
import soundfile as sf

from assets import digest
from training import onset_ablation as ab
from training.verify_ballads import require


def summarize():
    root = ab.OUT
    data = ab.read(root / "消融数据.json")
    preview = ab.read(root / "架构预览.json")
    require(preview["guide"] == data["guide"] and preview["model"] == data["weights"],
            "两次实验缺少相同的基准输入与权重")
    for path, sha in preview["code"].items():
        require(digest(ab.ROOT / path) == sha, "预览代码已变更，请重新测量")
    require(data["code"] == digest(ab.Path(ab.__file__)), "消融代码已变更")

    def feature(events):
        return np.array([[a["bands"][0], a["centroid_ms"], a["vowel_db"], a["attack_db"]]
                         for a in events], dtype=np.float64)

    ref = feature(data["guide"])
    def summary(rows, arm):
        paired = {row["seed"]: feature(row["score"]) - ref for row in rows if row["arm"] == arm}
        require(len(paired) == len(ab.SEEDS), "缺少对应种子")
        return np.stack([paired[s] for s in ab.SEEDS])

    d = summary(data["runs"], "D")
    n = summary(preview["runs"], "next")
    archive = ab.read(ab.prev.BASE / "work/3/metrics.json")
    archived = {}
    for k in "ABCD":
        name = k + "_dry"
        path = ab.prev.SITE / "audio/3" / (name + ".wav")
        require(digest(path) == archive["checks"]["files"][name]["sha256"], "旧试听发生变化")
        x, sr = sf.read(path)
        require(sr == ab.SR, "采样率错误")
        archived[k] = (feature(ab.measure(x)) - ref)[:, 0].tolist()
    require(np.allclose(archived["D"], d[0, :, 0], atol=.002), "基准与八首对照不匹配")
    take = next(r for r in data["runs"] if r["seed"] == ab.SEEDS[0] and r["arm"] == "D")
    before = feature(take["stages"]["lift"]) - ref

    def stats(events):
        return dict(excess_db=events[:, :, 0].mean(0).tolist(),
                    centroid_ms=events[:, :, 1].mean(0).tolist(),
                    low_db=events[:, :, 0].min(0).tolist(), high_db=events[:, :, 0].max(0).tolist())

    songs = ab.read(root / "其他七首复核.json")["rows"]
    others = {}
    for key in ("D", "next"):
        peak = np.concatenate([s[key]["excess_db"] for s in songs])
        contour = np.concatenate([s[key]["contour_error_db"] for s in songs])
        others[key] = dict(count=int(peak.size), p90=float(np.percentile(peak, 90)),
                           above6=int((peak > 6.).sum()), contour=float(contour.mean()))
    return dict(words=["开", "记", "很"], seeds=list(ab.SEEDS), archived_db=archived,
                compressor_db=(d[0, :, 0]-before[:, 0]).tolist(),
                baseline=stats(d), preview=stats(n),
                paired_lower=(n[:, :, 0] < d[:, :, 0]).sum(0).tolist(),
                change_db=(n[:, :, 0]-d[:, :, 0]).tolist(),
                vowel_change_db=(n[:, :, 2]-d[:, :, 2]).mean(0).tolist(),
                other_songs_peak_metric=others)


if __name__ == "__main__":
    result = summarize()
    ab.record(ab.OUT / "配对复核.json", **result)
    print(result["paired_lower"], result["vowel_change_db"], result["compressor_db"])
