"""Validate a synthetic listening set without opening a server or touching real mixes."""
import base64
import json
import re
import shutil
import subprocess
from types import SimpleNamespace

import pytest

from training import fusion_listen as fusion, mix_listen


@pytest.fixture
def sample(tmp_path, monkeypatch):
    monkeypatch.setattr(fusion, "BASE", tmp_path)
    monkeypatch.setattr(fusion, "SITE", tmp_path / "site")
    monkeypatch.setattr(fusion, "OUT", tmp_path / "output" / "fixture.html")
    monkeypatch.setattr(fusion.sf, "info", lambda path: SimpleNamespace(
        frames=16*44100, samplerate=44100, channels=2, subtype="PCM_24"))
    app = fusion.player()
    for i in fusion.SONGS:
        folder = fusion.SITE / "audio" / str(i)
        record = fusion.BASE / "work" / str(i)
        folder.mkdir(parents=True)
        record.mkdir(parents=True)
        checks = {}
        for name in fusion.FILES:
            path = folder / (name + ".wav")
            path.write_bytes(f"fixture/{i}/{name}".encode())
            checks[name] = dict(sha256=app.digest(path), dbtp=-1.25, lufs=-16.)
        data = dict(title=f"片段{i}</script>", artist="测试", duration=16, start=210,
                    pitch=5, checks=dict(files=checks), private="hidden content")
        (record / "metrics.json").write_text(json.dumps(data), "utf8")
    return app


def test_only_24_expected_routes_and_no_port_leaks():
    earlier = mix_listen.player()
    app = fusion.player()
    assert earlier.PORT == 17877 and app.PORT == 17878
    assert "/audio/0/A_band.wav" in earlier.routes()
    assert app.routes() == app.Player.allowed
    assert {k for k, v in app.routes().items() if v[0] == "audio/wav"} == {
        f"/audio/{i}/{name}.wav" for i in range(8) for name in ("orig", "C_mix", "H_mix")}
    errors = []
    req = SimpleNamespace(path="/", headers={"Host":"localhost:17877"},
                          send_error=errors.append, allowed=app.Player.allowed)
    app.Player.do_GET(req)
    req.headers["Host"] = "127.0.0.1:17878"
    for req.path in ("/work/1/metrics.json", "/audio/0/A_band.wav", "/../secret"):
        app.Player.do_HEAD(req)
    assert errors == [403, 404, 404, 404]


def test_offline_files_clips_and_escaping(sample):
    fusion.main(["--pack"])
    offline = fusion.OUT.read_text("utf8")
    doc = sample.read(fusion.SITE / "manifest.json")
    assert json.loads(re.search(r'id="manifest">(.*?)</script>', offline).group(1)) == doc
    assert "片段0</script>" not in offline and "hidden content" not in offline
    assert "xiaodeng.fusion.v1." in offline and "xiaodeng.mix.v1." not in offline
    assert 'src="./' not in offline and 'href="./' not in offline
    assert re.findall(r'<button data-track="(.*?)">', offline) == ["mix", "original"]
    assert len(doc["songs"]) == 8 and offline.count('id="audio/') == 24
    for i, s in enumerate(doc["songs"]):
        refs = {s["original"], *(v["mix"] for v in s["variants"])}
        assert [v["id"] for v in s["variants"]] == ["C", "H"]
        assert refs == {f"audio/{i}/{k}.wav" for k in fusion.FILES}
        for ref in refs:
            content = base64.b64encode((fusion.SITE / ref).read_bytes()).decode()
            assert f'id="{ref}">{content}</script>' in offline
    (fusion.SITE / "audio/7/H_mix.wav").write_bytes(b"changed")
    with pytest.raises(ValueError, match="H_mix"):
        fusion.pack()
    assert fusion.OUT.read_text("utf8") == offline


@pytest.mark.parametrize("name", fusion.FILES)
def test_enforces_same_loudness_across_all_three_tracks(sample, name):
    path = fusion.BASE / "work/0/metrics.json"
    row = sample.read(path)
    check = row["checks"]["files"][name]
    check["lufs"] += .099
    path.write_text(json.dumps(row), "utf8")
    sample.song(0)
    check["lufs"] += .001
    path.write_text(json.dumps(row), "utf8")
    with pytest.raises(ValueError, match="0.1 LU"):
        sample.song(0)


def test_detect_unsafe_audio_duplicate_and_misalignment(sample, monkeypatch):
    path = fusion.BASE / "work/0/metrics.json"
    row = sample.read(path)
    checks = row["checks"]["files"]
    checks["orig"]["dbtp"] = .12
    path.write_text(json.dumps(row), "utf8")
    with pytest.raises(ValueError, match="电平"):
        sample.song(0)
    checks["orig"]["dbtp"] = -1.25
    shutil.copyfile(fusion.SITE / "audio/0/C_mix.wav", fusion.SITE / "audio/0/H_mix.wav")
    checks["H_mix"] = checks["C_mix"]
    path.write_text(json.dumps(row), "utf8")
    with pytest.raises(ValueError, match="重复"):
        sample.song(0)
    monkeypatch.setattr(fusion.sf, "info", lambda path: SimpleNamespace(
        frames=16*44100-1, samplerate=44100, channels=2, subtype="PCM_24"))
    with pytest.raises(ValueError, match="音轨"):
        sample.song(1)


@pytest.mark.skipif(not shutil.which("node"), reason="Node needed for player logic")
def test_deep_link_switches_blindness_and_unshifted_reference(sample):
    _, js = fusion.templates()
    doc = json.dumps(dict(voice="小灯 E", songs=[sample.song(i) for i in fusion.SONGS]))
    prelude = r"""
const assert=require("node:assert/strict");
const el=()=>({firstChild:{},lastChild:{},children:[{},{append(){}}],dataset:{},list:[],
  setAttribute(){},toggleAttribute(){},querySelector(){return this},getContext(){return this},
  append(b){this.list.push(b)},replaceChildren(){this.list=[]},
  clearRect(){},fillRect(){},setTransform(){},clientWidth:128,clientHeight:80});
const fields={};
const tabs=["mix","original"].map(track=>({...el(),dataset:{track},textContent:track}));
const document={getElementById:id=>fields[id]??=el(),createElement:el,addEventListener(){},
  querySelectorAll:s=>s==="[data-track]"?tabs:s.startsWith("#")?fields[s.split(" ")[0].slice(1)]?.list||[]:[]};
const window={devicePixelRatio:1,addEventListener(){}},localStorage={getItem(){},setItem(){}};
const history={replaceState(a,b,url){location.href=url.href}};
const location={href:"http://127.0.0.1:17878/?song=4&at=8.78"};
class ResizeObserver {observe(){}}
const requestAnimationFrame=()=>0,cancelAnimationFrame=()=>{};
const buffer=(n=16000)=>{
  const data=new Float32Array(n).fill(.5);
  return {duration:n/1000,numberOfChannels:2,sampleRate:1000,getChannelData:()=>data};
};
class OfflineAudioContext {async decodeAudioData(){return buffer()}}
class AudioContext {
  currentTime=0;
  createBuffer(ch,n){return buffer(n)}
  createBufferSource(){return {connect(x){return x},start(t){this.when=t},stop(){},disconnect(){}}}
  createGain(){return {gain:{setTargetAtTime(x){this.value=x}},connect(){},disconnect(){}}}
  resume(){return Promise.resolve()}
}
Math.random=()=>0;
"""
    checks = r"""
manifest=SPEC;
fetchOK=async()=>({arrayBuffer:async()=>new ArrayBuffer(0)});
(async()=>{
  await setup();
  assert.ok(ready && Math.abs(lo-7.78)<.0001 && hi===lo+2);
  assert.equal(path(),"audio/3/C_mix.wav");
  assert.equal(new URL(location.href).searchParams.get("at"),"8.78");
  await play();
  const common=group;
  assert.equal(group.nodes.size,3);
  for(const {source} of group.nodes.values()){
    assert.equal(source.when,group.start);
    assert.equal(source.buffer.duration,2);
    assert.equal(source.buffer.getChannelData(0)[0],0);
  }
  ctx.currentTime=group.start+.4;
  const here=position();
  const key=k=>keys({key:k,target:{tagName:"BODY"},preventDefault(){}});
  function playing(wave){
    assert.equal(path(),"audio/3/"+wave+".wav");
    assert.deepEqual([...group.nodes].filter(([,n])=>n.gain.gain.value===1).map(([k])=>k),[path()]);
    assert.equal(group,common);
    assert.equal(position(),here);
  }
  fields.swap.onclick(); playing("H_mix");
  key("c");playing("C_mix");
  key("h");playing("H_mix");
  key("r");playing("orig");
  for(const text of [fields.now.textContent,fields.settings.textContent]){
    assert.ok(text.includes("原调") && !text.includes("半音"));
  }
  key("r");playing("H_mix");
  assert.ok(fields.settings.textContent.includes("+5 半音"));
  key("1");playing("C_mix");
  toggleBlind();playing("H_mix");
  key("c");playing("H_mix");
  key("x");playing("C_mix");
  key("1");playing("H_mix");
  vote(selected);toggleBlind();playing("H_mix");
  assert.equal(entry.vote,"H");
  fields.near.onclick();assert.ok(Math.abs(lo-(here-1))<.0001);
  await fields.quick.list[4].onclick();
  assert.equal(path(),"audio/7/H_mix.wav");
  assert.equal(new URL(location.href).searchParams.get("at"),"13.61");
  assert.equal(lo,12.61);
  assert.equal(hi,14.61);
})().catch(e=>{console.error(e);process.exitCode=1});
""".replace("SPEC", doc)
    script = prelude + js[:js.index('fetchOK("./manifest.json").then')] + checks + "\n})();"
    result = subprocess.run([shutil.which("node"), "-"], input=script, encoding="utf8",
                            capture_output=True, timeout=12)
    assert result.returncode == 0, result.stderr
