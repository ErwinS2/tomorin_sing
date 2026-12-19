import base64
import json
import re
import shutil
import subprocess

import numpy as np
import pytest

from training import onset_listen as trial


SR = trial.SR


def manifest(html):
    return json.loads(re.search(r'id="manifest">(.*?)</script>', html).group(1))


def test_track_selection_guide_crop_and_optional_preview(tmp_path, monkeypatch):
    y = np.ones(16*SR, dtype="f")
    source = np.zeros((24*SR, 2), dtype="f")
    source[4*SR:20*SR, 1] = 1
    guide = tmp_path / "dry.wav"
    monkeypatch.setattr(trial.sf, "read", lambda path, dtype: (source if path == guide else y, SR))
    tracks = trial.load(tmp_path, guide)
    assert set(tracks) == {"D", "C", "guide", "no_index", "no_latent", "no_exc_noise",
                           "no_source", "no_phrase", "original_key", "no_partials", "no_gaps", "delay_period"}
    np.testing.assert_array_equal(tracks["guide"], y*.5)
    for key in trial.OPTIONAL:
        (tmp_path / (key + ".wav")).touch()
    assert list(trial.load(tmp_path, guide)) == list(trial.TRACKS)


@pytest.mark.parametrize("length,rate", [(16*SR-1, SR), (16*SR, 48000), (16*SR, SR)])
def test_reject_misaligned_or_nonfinite_take(tmp_path, monkeypatch, length, rate):
    x = np.zeros(length, dtype="f")
    if rate == SR and length == 16*SR:
        x[0] = np.nan
    monkeypatch.setattr(trial.sf, "read", lambda path, dtype: (x, rate))
    with pytest.raises(ValueError, match="D"):
        trial.load(tmp_path)


def test_embedded_pcm_loudness_shared_peak_trim_and_markers():
    t = np.arange(16*SR)/SR
    y = (.01*np.sin(2*np.pi*200*t)).astype("f")
    y[3*SR] = .35
    before = y.copy()
    rows, streams = trial.encode({"D":y, "guide":y*.4, "next":y*.75})
    np.testing.assert_array_equal(y, before)
    assert np.ptp([r["lufs"] for r in rows]) < .025
    assert max(r["lufs"] for r in rows) < -16
    assert -1.51 < max(r["dbtp"] for r in rows) < -1.49
    for data in streams.values():
        raw = base64.b64decode(data, validate=True)
        assert len(raw) == 3*16*SR
        pcm = np.frombuffer(raw, dtype="u1").reshape(-1, 3)
        decoded = (pcm @ np.array([1, 256, 65536], dtype="i4") << 8) / 2**31
        assert abs(trial.audio.loudness(decoded)-rows[0]["lufs"]) < .025
        assert trial.audio.true_peak(decoded) <= -1.2
    html = trial.document(rows, streams)
    assert "尚未独立重训" in html
    assert "fetch(" not in html and " src=" not in html and " href=" not in html
    doc = manifest(html)
    assert [t["pitch"] for t in doc["tracks"]] == [5, 0, 5]
    assert doc["origin"] == 202
    assert [(t["at"], t["start"]) for t in doc["points"]] == [(4.69,3.69),(8.78,7.78),(15.11,14)]
    assert html.count('type="application/octet-stream"') == 3


def test_silent_take_is_rejected():
    with pytest.raises(ValueError, match="无有效响度"):
        trial.encode({"D":np.zeros(16*SR, dtype="f")})


@pytest.mark.skipif(not shutil.which("node"), reason="Node needed to exercise player logic")
def test_shared_audio_clock_switch_pause_loop_and_seek():
    rows = [dict(key=k,name=k,detail="",pitch=5,lufs=-16,dbtp=-2) for k in ("D","next","guide")]
    spec = manifest(trial.document(rows, {}))
    setup = r"""
const assert = require("node:assert/strict");
const element = () => ({style:{},value:.8,append(){},setAttribute(){},replaceChildren(){},click(){this.onclick()}});
const fields = {};
const document = {getElementById:id=>fields[id]??=element(), createElement:element, addEventListener(){}};
const requestAnimationFrame = () => {};
const atob = s=>Buffer.from(s,"base64").toString("latin1");
const config = SPEC;
fields.manifest = {textContent:JSON.stringify(config)};
for(const {key} of config.tracks) fields["pcm-"+key] = {textContent:Buffer.from([0,0,192]).toString("base64").repeat(config.sr*16)};
class AudioContext {
  currentTime = 0;
  createGain(){return {connect(){},gain:{setValueAtTime(x){this.value=x},cancelAndHoldAtTime(){},
    linearRampToValueAtTime(x){this.value=x}}}}
  createBuffer(n,size,rate){return {getChannelData:()=>new Float32Array(size),size,rate}}
  createBufferSource(){return {start(t,p){this.when=t;this.offset=p},stop(){},connect(){}}}
  resume(){return Promise.resolve()}
}
""".replace("SPEC", json.dumps(spec))
    probe = r"""
assert.equal(samples.D[168],-.5);
assert.equal(song(15.11),"3:37.11");
$("play").click();
const first = group;
assert.equal(first.sources.length,3);
assert.ok(first.sources.every(s=>s.when===first.at && s.loop && s.buffer.size===2*sr));
audio.currentTime = first.at+2.75;
buttons.next.click();
assert.equal(group,first);
assert.equal(first.gains.D.value,0);
assert.equal(first.gains.next.value,1);
assert.equal(elapsed(),.75);
$("play").click();
assert.equal(group,null);
assert.equal(position,.75);
$("play").click();
assert.ok(group.sources.every(s=>s.offset===.75));
choose(2);
assert.equal(start(),14);
audio.currentTime = group.at+.5;
$("repeat").click();
assert.equal(start(),0);
assert.ok(group.sources.every(s=>!s.loop && s.buffer.size===16*sr && s.offset===14.5));
first.sources[0].onended();
assert.ok(group);
$("seek").value=10;
$("seek").oninput();
$("seek").onchange();
assert.equal(position,10);
group.sources[0].onended();
assert.equal(group,null);
assert.equal(position,0);
"""
    result = subprocess.run([shutil.which("node"), "-"], input=setup+trial.PLAYER+probe,
                            encoding="utf8", capture_output=True, timeout=20)
    assert result.returncode == 0, result.stderr
