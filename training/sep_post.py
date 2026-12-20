"""Two offline vocal-only passes for the A/B/C separation listening set.

Use python -m training.sep_post --download to fetch the pinned public assets,
or --check to verify them locally. run_post returns the original lead estimate
for backing subtraction and a separate dry version for voice conversion.
"""
import argparse

import numpy as np
import yaml

from assets import MODELS, digest, download
from training.gpu_slot import gpu_task


HOME = MODELS / "sep3" / "post"
LEAD = "karaoke_bs_roformer_anvuew"
DRY = "dereverb_echo_mbr_v2_sdr_dry_13.4843"
FILES = {
    LEAD: (
        "https://huggingface.co/anvuew/karaoke_bs_roformer/resolve/0d4423d42e12cf2ba39ae09171028507b8a2a7be/",
        {
            LEAD + ".yaml": "5cb3f127ecbc6a8e37f31ea7e05f60f360a44da43e857bde805b7b68558f6338",
            LEAD + ".ckpt": "206d04757cb5f75ca3b55f8a0a48f5c26aa2351d4ff3c7adbfc9affa30ea3ae4",
        },
    ),
    DRY: (
        "https://huggingface.co/Sucial/Dereverb-Echo_Mel_Band_Roformer/resolve/9c83bf27196213e6107cf0de5ff2d06d56a46876/",
        {
            "config_dereverb_echo_mbr_v2.yaml": "fb26df515b5acc81aa0a281920decd849588d8d09171e9c20fb8cbd5d2efc120",
            DRY + ".ckpt": "396432f5af25992fe82d0286634bd879027c073721db6ab10199e75459708b9f",
        },
    ),
}


def _verified(name, install=False):
    base, files = FILES[name]
    paths = {}
    for filename, sha in files.items():
        path = HOME / filename
        if install:
            download(path, base + filename, sha)
        if not path.is_file() or digest(path) != sha:
            raise ValueError(f"文件缺失或校验失败，运行 python -m training.sep_post --download 重新获取 {filename}")
        paths[path.suffix] = path
    return paths


def _load(name, device):
    import torch
    from cover.audio import SR
    from vendor.roformer.bs_roformer import BSRoformer
    from vendor.roformer.mel_band_roformer import MelBandRoformer

    paths = _verified(name)
    cfg = yaml.safe_load(paths[".yaml"].read_text("utf8").replace("!!python/tuple", ""))
    params = cfg["model"]
    # Our vendored MelBandRoformer has no optional linear-attention block.
    if name == DRY and params.get("linear_transformer_depth") == 0:
        del params["linear_transformer_depth"]
    for key in ("freqs_per_bands", "multi_stft_resolutions_window_sizes"):
        if key in params:
            params[key] = tuple(params[key])
    net_cls, target = (BSRoformer, "Vocals") if name == LEAD else (MelBandRoformer, "dry")
    size = params["stft_hop_length"] * (cfg["inference"]["dim_t"] - 1)
    if (cfg["training"]["target_instrument"] != target or cfg["audio"]["sample_rate"] != SR
            or size != cfg["audio"]["chunk_size"] or not params["stereo"] or params["num_stems"] != 1):
        raise ValueError(f"{name} 的输出目标或输入参数不匹配")
    # Construction initializes CPU parameters before replacing them with the
    # checkpoint. Preserve the caller's RNG on cache misses as on cache hits.
    with torch.random.fork_rng(devices=[]):
        net = net_cls(**params)
    state = torch.load(paths[".ckpt"], map_location="cpu", weights_only=True)
    net.load_state_dict(state.get("state_dict", state.get("model", state)), strict=True)
    return net.eval().to(device), size, cfg["inference"]["num_overlap"]


@gpu_task
def separate_stage(audio, name, device, update=None):
    from cover.separate import overlap_add, predict_fp32
    from cover.voice import clean
    from training import thermal

    def progress(done, total):
        if update is not None:
            update(done, total)
        if done % 2 == 0 or done == total:
            if update is None:
                print(f"{name} {done}/{total}", flush=True)
            if str(device).startswith("cuda"):
                thermal.pause_if_hot(block=True)

    # Process one window at a time to keep peak VRAM low. No stem normalization.
    if str(device).startswith("cuda"):
        thermal.pause_if_hot(block=True)
    net, size, overlap = _load(name, device)
    try:
        return overlap_add(audio, size, overlap, lambda x: predict_fp32(net, x, device), progress)
    finally:
        del net
        clean()


@gpu_task
def run_post(vocals, device="cuda"):
    """Return (lead, dry_lead) as frame-aligned 44.1 kHz stereo float32 arrays."""
    vocals = np.asarray(vocals, dtype=np.float32)
    if vocals.ndim != 2 or vocals.shape[1] != 2 or not len(vocals) or not np.isfinite(vocals).all():
        raise ValueError("需要非空、有限的 44.1 kHz 双声道人声，形状应为 (帧数, 2)")
    lead = separate_stage(vocals, LEAD, device)
    return lead, separate_stage(lead, DRY, device)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="主唱及去混响模型校验")
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--download", action="store_true", help="下载并校验预训练模型和配置")
    action.add_argument("--check", action="store_true", help="仅离线校验已有文件")
    args = parser.parse_args()
    for stage in FILES:
        _verified(stage, args.download)
        print("OK", stage)
