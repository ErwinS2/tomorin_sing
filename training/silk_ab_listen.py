"""Listen to the original D render and three reversible denoising settings."""
import argparse
from http.server import ThreadingHTTPServer
import importlib.util

from training import silk_listen


ROOT = silk_listen.ROOT
BASE = ROOT / "训练记录" / "D版毛刺对照"
SITE = BASE / "site"
OUT = ROOT / "输出" / "D版毛刺对照.html"
PORT = 17870
LABELS = {
    "A": ("D 原版", "保留上轮 D 版的原始推理。先听持续元音里的沙响，再听咬字和换气。"),
    "B": ("稳态降噪", "减弱持续元音的随机扰动。听长音是否更平稳，尾音是否仍然自然。"),
    "C": ("谐波间降噪", "只减弱谐波之间的高频杂声。听高音是否还会发刺，齿音是否清楚。"),
    "D": ("两项联合", "同时使用第 2 版和第 3 版的降噪。听毛刺是否进一步减少，气声和细节是否保留。"),
}


def templates():
    html, js = silk_listen.templates()
    html = silk_listen._adapt(html, {
        "去毛刺四版试听": "D版毛刺对照",
        "原自然版疑似有毛刺的位置": "D 原版疑似有毛刺的位置",
    })
    js = silk_listen._adapt(js, {
        "xiaodeng.silk.v1.": "xiaodeng.silk-ab.v1.",
        "四版使用同一份主唱，均经 Ugamii 七模型融合、提取主唱、去混响。":
            "四版共用上轮 D 版模型和同一份去混响主唱，只改变推理时的降噪设置。",
        # Keep the selected audio ID and the vote. Restore fixed shortcut numbers
        # on reveal, showing the former blind number beside the named result.
        "entry.revealed = true;": """entry.revealed = true;
      entry.blindOrder = entry.order;
      entry.order = ids();""",
        'return (entry.revealed ? number(id) + " · " : "") + variant(id).name;':
            """const previous = entry.blindOrder?.indexOf(id) ?? -1;
    return number(id) + " · " + variant(id).name
      + (previous < 0 ? "" : "（盲听 " + (previous + 1) + "）");""",
        'b.firstChild.textContent = entry.blind ? i + 1 : entry.revealed ? (i + 1) + " · " + id : id;':
            "b.firstChild.textContent = i + 1;",
    })
    return html, js


def _package():
    # silk_listen binds paths at module scope. Use a private copy so packing or
    # serving here never changes the historical player, even in one process.
    spec = importlib.util.spec_from_file_location("training._silk_ab", silk_listen.__file__)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.BASE, module.SITE, module.OUT = BASE, SITE, OUT
    module.PORT, module.LABELS, module.templates = PORT, LABELS, templates
    return module


def player():
    return _package().player()


def pack():
    _package().pack()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="D版毛刺对照")
    parser.add_argument("--pack", action="store_true", help="核验四首歌的试听轨并生成离线页")
    parser.add_argument("--serve", action="store_true", help="仅在本机提供试听服务")
    args = parser.parse_args()
    if args.pack:
        pack()
    if args.serve:
        if not (SITE / "manifest.json").is_file():
            parser.error("请先用 --pack 生成试听清单")
        with ThreadingHTTPServer(("127.0.0.1", PORT), player().Player) as server:
            print(f"http://127.0.0.1:{PORT}/", flush=True)
            server.serve_forever()
