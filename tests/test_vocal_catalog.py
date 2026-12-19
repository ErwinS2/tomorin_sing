import json
import re
import shutil
import subprocess
from urllib.parse import unquote

import pytest

from training import vocal_catalog as catalog


def build(root, records):
    folder = root / "训练素材" / "发声分类"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "分类结果.json").write_text(json.dumps(records, ensure_ascii=False), encoding="utf-8-sig")
    page = catalog.pack(root)
    assert page == folder / "逐段复听.html"
    html = page.read_text(encoding="utf8")
    payload = re.search(r'<script id="catalog" type="application/json">(.*?)</script>', html, re.S)
    return html, json.loads(payload.group(1))


@pytest.fixture
def records():
    first = dict(id="T001", group="train", title="长音练习", path="训练/一.npz",
                 listen="训练素材/发声分类/原音/片段 #1%.wav", start=40, end=44.5, duration=4.5,
                 note="句尾轻轻收声", reason="连续音高", status="保留", hz=350.1,
                 song_source="https://example.org/listen?id=abc&t=40", duplicate_of="",
                 tags=["长音", "高音", "长音"], spots=[dict(label="滑音", start=.3, end=1.25)])
    duplicate = dict(first, id="S001", group="selected", duplicate_of="T001", tags=["长音"],
                     path="精选/一.wav", listen="精选/一.wav", duration=4.49, spots=[])
    third = dict(id="P001", group="pending", title="清唱", tags=["高音", "轻声"], status="待核",
                 listen="待选/三.wav", duration=2, spots=None, song_source=None)
    fourth = dict(id="W001", group="web", title="网络片段", listen="", duration=1, status="待核")
    return [first, duplicate, third, fourth]


def test_pack_local_playable_urls_and_untrusted_text(tmp_path, records):
    records[0]["note"] = "</script><img src=x onerror=alert(1)>"
    records[0]["unused"] = "omitted-extra-field"
    html, rows = build(tmp_path, records)
    assert "声学候选不等于确认的唱法，时长按片段去重" in html
    assert "omitted-extra-field" not in html and "<img src=x" not in html
    assert rows[0]["note"] == records[0]["note"]
    assert rows[0]["path"].endswith(".npz") and rows[0]["listen"].endswith(".wav")
    assert "%23" in rows[0]["listen"] and "%25" in rows[0]["listen"]
    assert unquote(rows[0]["listen"]) == "原音/片段 #1%.wav"
    assert unquote(rows[1]["listen"]) == "../../精选/一.wav"
    assert rows[0]["tags"] == ["长音", "高音"]
    assert rows[0]["song_source"] == records[0]["song_source"]
    assert rows[0]["spots"] == records[0]["spots"]
    assert html.count("<audio ") == 1 and "fetch(" not in html and "base64," not in html
    assert 'rel="noopener noreferrer"' in html


def test_nulls_unsafe_paths_and_outside_spots(tmp_path):
    invalid = ["https://example.org/x.wav", "../../external.wav", "C:/x.wav", "/a.wav", "a.npz", None]
    records = [dict(id=str(i), title=None, song_source="javascript:alert(1)", listen=path,
                    tags=None, start=3, end=7, duration=None, hz=float("nan"), note=None, status=None,
                    spots=[dict(start=3.5, end=5), None, dict(start=None, end=4),
                           dict(start=4.1, end=5), dict(start=1, end=.4)])
               for i, path in enumerate(invalid)]
    _, rows = build(tmp_path, records)
    for row in rows:
        assert not row["listen"] and not row["song_source"]
        assert row["hz"] is None and row["duration"] == 4 and row["tags"] == ["未标注"]
        assert row["spots"] == [dict(start=3.5, end=4, label="标注")]
    assert build(tmp_path, [])[1] == []
    with pytest.raises(ValueError, match="记录数组"):
        build(tmp_path, {"records": []})


@pytest.mark.skipif(not shutil.which("node"), reason="Node required for offline UI checks")
def test_filter_dedup_jump_loop_and_switch_with_one_player(tmp_path, records):
    html, rows = build(tmp_path, records)
    script = re.search(r"<script>(.*?)</script>", html, re.S).group(1)
    # Run the actual event handlers without opening a browser or playing audio.
    setup = r"""
const assert = require("node:assert/strict");
class Element {
  constructor() { this.children = []; this.value = ""; this.paused = true; this.readyState = 0; }
  append(...nodes) { this.children.push(...nodes); }
  replaceChildren(...nodes) { this.children = nodes; }
  get lastChild() { return this.children.at(-1); }
  setAttribute(k,v) { this[k] = String(v); }
  removeAttribute(k) { delete this[k]; }
  getBoundingClientRect() { return {top:0,bottom:1}; }
  pause() { this.paused = true; }
  play() { this.paused = false; return Promise.resolve(); }
  load() { this.readyState = 0; this.currentTime = 0; }
}
const fields = Object.fromEntries(IDS.map(id => [id,new Element()]));
fields.catalog.textContent = PAYLOAD;
const document = {
  getElementById(id) { return fields[id]; },
  createElement() { return new Element(); },
  addEventListener(k,f) { this[k] = f; }
};
function cancelAnimationFrame() {}
function requestAnimationFrame() { return 1; }
""".replace("IDS", json.dumps(re.findall(r' id="([^"]+)"', html))).replace(
        "PAYLOAD", json.dumps(json.dumps(rows)))
    probe = """
assert.equal(fields.stat.textContent, "4 条记录 · 去重 3 段 · 00:07.5");
assert.equal(current.id, "T001");
assert.ok(audio.paused);
fields.list.children[0].onclick();
assert.ok(!audio.paused);
fields.list.children[0].onclick();
assert.ok(audio.paused);
fields.spots.children[0].onclick();
assert.equal(pending, .3);
audio.readyState = 1;
audio.onloadedmetadata();
assert.equal(audio.currentTime, .3);
assert.ok(!audio.paused);
audio.currentTime = 1.28;
audio.ontimeupdate();
assert.equal(audio.currentTime, .3);
fields.next.onclick();
assert.equal(current.id, "S001");
assert.equal(spot, null);
assert.equal(pending, null);
assert.equal(audio.src, rows[1].listen);
fields.loop.onclick();
assert.ok(audio.loop);
fields.duplicate.onclick();
assert.equal(current.id, "T001");
assert.ok(!audio.loop);
chips.get("高音").onclick();
assert.equal(shown.length, 2);
chips.get("长音").onclick();
assert.equal(shown.length, 3);
assert.equal(fields.stat.textContent, "3 条记录 · 去重 2 段 · 00:06.5");
fields.group.value = "已筛选";
fields.group.onchange();
assert.equal(current.id, "S001");
assert.equal(fields.stat.textContent, "1 条记录 · 去重 1 段 · 00:04.5");
fields.clear.onclick();
fields.status.value = "待核";
fields.status.onchange();
assert.equal(shown.length, 2);
assert.ok(fields.source.hidden && !fields.source.href);
fields.search.value = "清唱 p001";
fields.search.oninput();
assert.equal(shown.length, 1);
assert.equal(current.id, "P001");
fields.search.value = "不匹配";
fields.search.oninput();
assert.equal(current, null);
assert.ok(fields.player.hidden && !fields.empty.hidden && !audio.src);
fields.clear.onclick();
document.keydown({key:"ArrowRight",target:{tagName:"BODY"},preventDefault(){}});
assert.equal(current.id, "S001");
fields.list.children[3].onclick();
assert.ok(!audio.src && !fields.error.hidden);
"""
    result = subprocess.run([shutil.which("node"), "--v8-pool-size=1", "-"],
                            input=setup + script + probe, capture_output=True, encoding="utf8", timeout=10)
    assert result.returncode == 0, result.stderr
