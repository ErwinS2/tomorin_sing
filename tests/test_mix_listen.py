import base64
import json
import re
import shutil
import subprocess
from types import SimpleNamespace

import pytest

from training import mix_listen as mix, stage06_listen


def test_local_files_are_allowlisted_and_stage_player_is_unchanged():
    parent = stage06_listen.player()
    app = mix.player()
    assert parent.PORT == 17876 and app.PORT == 17877
    assert "/audio/0/E_room.wav" in parent.routes()
    assert app.routes() == app.Player.allowed
    files = {k: v for k, (mime, v) in app.routes().items() if mime == "audio/wav"}
    assert len(files) == 8*9
    assert all(path == mix.SITE / key[1:] for key, path in files.items())
    errors = []
    request = SimpleNamespace(headers={"Host": "localhost:17876"}, path="/audio/0/A_mix.wav",
                              send_error=errors.append, allowed=app.routes())
    app.Player.do_GET(request)
    request.headers["Host"] = "127.0.0.1:17877"
    for request.path in ("/audio/0/E_room.wav", "/work/0/metrics.json", "/../secret", "/audio/8/back.wav"):
        app.Player.do_HEAD(request)
    assert errors == [403,404,404,404,404]


@pytest.fixture
def sample(tmp_path, monkeypatch):
    monkeypatch.setattr(mix, "BASE", tmp_path)
    monkeypatch.setattr(mix, "SITE", tmp_path / "site")
    monkeypatch.setattr(mix, "OUT", tmp_path / "offline" / "compare.html")
    monkeypatch.setattr(mix.sf, "info", lambda path: SimpleNamespace(
        frames=16*44100, samplerate=44100, channels=2, subtype="PCM_24"))
    app = mix.player()
    for i in mix.SONGS:
        work = mix.BASE / "work" / str(i)
        clips = mix.SITE / "audio" / str(i)
        work.mkdir(parents=True)
        clips.mkdir(parents=True)
        files = {}
        for name in mix.FILES:
            wav = clips / (name + ".wav")
            wav.write_bytes(f"fixture-{i}-{name}".encode())
            # The three types need different reference loudness.
            level = -20 if name.endswith("_vocal") else -18 if name in ("back","A_band","B_band") else -16
            files[name] = dict(sha256=app.digest(wav), lufs=level, dbtp=-1.1)
        meta = dict(title=f"小样{i}</script>", artist="测试", duration=16, start=80.5,
                    pitch=5 if i < 7 else -2, checks=dict(files=files), private="hidden-value")
        (work/"metrics.json").write_text(json.dumps(meta), encoding="utf8")
    return app


def test_offline_manifest_stem_sharing_and_inventory(sample):
    mix.main(["--pack"])
    page = mix.OUT.read_text("utf8")
    doc = sample.read(mix.SITE / "manifest.json")
    assert json.loads(re.search(r'id="manifest">(.*?)</script>', page).group(1)) == doc
    assert 'src="./' not in page and 'href="./' not in page and 'id="room"' not in page
    assert "小样0</script>" not in page and "hidden-value" not in page
    assert "xiaodeng.mix.v1." in page and "xiaodeng.stage06" not in page
    assert page.count('id="audio/') == 72
    assert len(doc["songs"]) == 8
    for i, song in enumerate(doc["songs"]):
        a, c, b = song["variants"]
        assert [a["id"],c["id"],b["id"]] == list("ACB")
        assert b["band"] == c["band"] == f"audio/{i}/B_band.wav"
        assert a["vocal"] == b["vocal"] == f"audio/{i}/A_vocal.wav"
        refs = {song["original"], song["back"]}
        for v in song["variants"]:
            refs.update(v[k] for k in ("mix","band","vocal"))
        assert refs == {f"audio/{i}/{k}.wav" for k in mix.FILES}
        for ref in refs:
            content = base64.b64encode((mix.SITE / ref).read_bytes()).decode("ascii")
            assert f'id="{ref}">{content}</script>' in page
    (mix.SITE / "audio/7/B_band.wav").write_bytes(b"changed")
    with pytest.raises(ValueError, match="B_band"):
        mix.pack()
    assert page == mix.OUT.read_text("utf8")


@pytest.mark.parametrize("name", ["orig","back","B_mix","A_band","C_vocal"])
def test_strict_loudness_threshold_within_each_type(sample, name):
    path = mix.BASE / "work/0/metrics.json"
    row = sample.read(path)
    check = row["checks"]["files"][name]
    check["lufs"] += .099
    path.write_text(json.dumps(row), encoding="utf8")
    sample.song(0)
    check["lufs"] += .001
    path.write_text(json.dumps(row), encoding="utf8")
    with pytest.raises(ValueError, match="0.1 LU"):
        sample.song(0)


def test_reject_misalignment_or_unsafe_peak(sample, monkeypatch):
    path = mix.BASE / "work/0/metrics.json"
    row = sample.read(path)
    row["checks"]["files"]["C_mix"]["dbtp"] = .2
    path.write_text(json.dumps(row), encoding="utf8")
    with pytest.raises(ValueError, match="电平"):
        sample.song(0)
    monkeypatch.setattr(mix.sf, "info", lambda path: SimpleNamespace(
        frames=16*44100-1, samplerate=44100, channels=2, subtype="PCM_24"))
    with pytest.raises(ValueError, match="音轨"):
        sample.song(1)


@pytest.mark.skipif(not shutil.which("node"), reason="Node needed for player logic")
def test_switching_stems_blindness_and_loop_share_audio_clock(sample):
    _, js = mix.templates()
    config = json.dumps(dict(voice="小灯", songs=[sample.song(i) for i in mix.SONGS]))
    setup = r"""
const assert = require("node:assert/strict");
const element = () => ({firstChild:{},lastChild:{},children:[{},{append(){}}],dataset:{},
  setAttribute(){},toggleAttribute(){},querySelector(){return this},getContext(){return this},
  append(b){(this.list??=[]).push(b)},replaceChildren(){this.list=[]},
  clearRect(){},fillRect(){},setTransform(){},clientWidth:128,clientHeight:80});
const fields = {};
const tabs = ["mix","band","vocal","original","back"].map(track=>({...element(),dataset:{track},textContent:track}));
const document = {getElementById:id=>fields[id]??=element(),createElement:element,addEventListener(){},
  querySelectorAll:s=>s==="[data-track]"?tabs:s.startsWith("#")?fields[s.split(" ")[0].slice(1)]?.list||[]:[]};
const window = {devicePixelRatio:1,addEventListener(){}};
const history = {replaceState(a,b,url){location.href=url.href}};
const location={href:"http://localhost:17877/?song="+encodeURIComponent("小样3</script>")+"&at=8.78"};
const localStorage={getItem(){return null},setItem(){}};
class ResizeObserver {observe(){}}
const requestAnimationFrame=()=>0, cancelAnimationFrame=()=>{};
const buffer = (n=16000) => {
  const data = new Float32Array(n).fill(.5);
  return {duration:n/1000,numberOfChannels:2,sampleRate:1000,getChannelData:()=>data};
};
class OfflineAudioContext {async decodeAudioData(){return buffer()}}
class AudioContext {
  currentTime=0;
  createBuffer(ch,n){return buffer(n)}
  createBufferSource(){return {connect(x){return x},start(t,p){this.when=t;this.offset=p},
                                stop(){},disconnect(){}}}
  createGain(){return {gain:{setTargetAtTime(x){this.value=x}},connect(){},disconnect(){}}}
  resume(){return Promise.resolve()}
}
Math.random=()=>0;
"""
    probe = r"""
manifest = SPEC;
fetchOK = async () => ({arrayBuffer:async()=>new ArrayBuffer(0)});
(async () => {
  await setup();
  assert.ok(ready);
  assert.equal(path(),"audio/3/A_mix.wav");
  assert.ok(Math.abs(lo-7.78)<.0001 && hi===lo+2);
  assert.equal(new URL(location.href).searchParams.get("at"),"8.78");
  await play();
  const same=group;
  assert.equal(group.nodes.size,9);
  for(const {source} of group.nodes.values()){
    assert.equal(source.when,group.start);
    assert.equal(source.buffer.duration,2);
    assert.equal(source.buffer.getChannelData(0)[0],0);
  }
  ctx.currentTime=group.start+.4;
  const here=position();
  const key=k=>keys({key:k,target:{tagName:"BODY"},preventDefault(){}});
  const assertTrack=wave=>{
    assert.equal(path(),"audio/3/"+wave+".wav");
    assert.deepEqual([...group.nodes].filter(([k,n])=>n.gain.gain.value===1).map(([k])=>k),[path()]);
    assert.equal(group,same);
    assert.equal(position(),here);
  };
  fields.swap.onclick(); assertTrack("C_mix");
  key("i"); assertTrack("B_band");
  key("a"); assertTrack("A_band");
  key("g"); assertTrack("back"); key("g"); assertTrack("A_band");
  key("b"); assertTrack("B_band"); key("v"); assertTrack("A_vocal");
  key("m"); assertTrack("B_mix"); key("c"); assertTrack("C_mix");
  key("v"); assertTrack("C_vocal");
  key("r"); assertTrack("orig"); key("r"); assertTrack("C_vocal");
  key("m"); toggleBlind();
  assert.equal(entry.order.join(""),"CAB");
  assert.equal(fields.versions.list.filter(b=>!b.hidden).length,2);
  key("3"); key("a"); assertTrack("C_mix");
  key("x"); assertTrack("A_mix");
  key("i"); assertTrack("A_band");
  key("1"); assertTrack("B_band");
  vote(selected); toggleBlind(); assertTrack("B_band");
  assert.equal(entry.vote,"C");
  fields.near.onclick();
  assert.ok(Math.abs(lo-(here-1))<.0001);
  await fields.quick.list[4].onclick();
  assert.equal(path(),"audio/7/B_band.wav");
  assert.equal(new URL(location.href).searchParams.get("song"),song.title);
  assert.equal(new URL(location.href).searchParams.get("at"),"13.61");
  assert.equal(lo,12.61);
  assert.equal(hi,14.61);
  assert.equal(group.nodes.size,9);
})().catch(e=>{console.error(e);process.exitCode=1});
""".replace("SPEC", config)
    run = setup + js[:js.index('fetchOK("./manifest.json").then')] + probe + "\n})();"
    result = subprocess.run([shutil.which("node"), "-"], input=run, encoding="utf8",
                            capture_output=True, timeout=12)
    assert result.returncode == 0, result.stderr
