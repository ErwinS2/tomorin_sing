"""Synthetic traces only. Do not publish, start a service or open real recordings."""
import base64
import json
import re
import shutil
import subprocess
from types import SimpleNamespace

import pytest

from training import fusion_listen, parts_listen as parts


@pytest.fixture
def sample(tmp_path, monkeypatch):
    monkeypatch.setattr(parts, "BASE", tmp_path)
    monkeypatch.setattr(parts, "SITE", tmp_path / "site")
    monkeypatch.setattr(parts, "OUT", tmp_path / "output" / "fixture.html")
    monkeypatch.setattr(parts.sf, "info", lambda path: SimpleNamespace(
        frames=16*44100, samplerate=44100, channels=2, subtype="PCM_24"))
    app = parts.player()
    for i in parts.SONGS:
        folder = parts.SITE / "audio" / str(i)
        record = parts.BASE / "work" / str(i)
        folder.mkdir(parents=True)
        record.mkdir(parents=True)
        checks = {}
        for name in parts.FILES:
            path = folder / (name + ".wav")
            path.write_bytes(f"fixture/{i}/{name}".encode())
            lufs = -18.25 if name in ("back", "H_band", "J_band") else -16.
            checks[name] = dict(sha256=app.digest(path), dbtp=-1.25, lufs=lufs)
        data = dict(title=f"片段{i}</script>", artist="测试", duration=16, start=210,
                    pitch=5, checks=dict(files=checks), private="hidden content")
        (record / "metrics.json").write_text(json.dumps(data), "utf8")
    return app


def test_routes_and_per_server_host():
    prior = fusion_listen.player()
    app = parts.player()
    assert prior.PORT == 17878 and app.PORT == 17879
    assert "/audio/0/C_mix.wav" in prior.routes()
    assert app.routes() == app.Player.allowed and "/parts_compare.js" in app.routes()
    assert {key for key, (mime, _) in app.routes().items() if mime == "audio/wav"} == {
        f"/audio/{i}/{name}.wav" for i in range(8)
        for name in ("orig", "back", "H_band", "J_band", "H_mix", "J_mix")}
    errors = []
    req = SimpleNamespace(path="/", headers={"Host":"localhost:17878"},
                          send_error=errors.append, allowed=app.Player.allowed)
    app.Player.do_GET(req)
    req.headers["Host"] = "127.0.0.1:17879"
    for req.path in ("/work/1/metrics.json", "/audio/0/C_mix.wav", "/../secret"):
        app.Player.do_HEAD(req)
    assert errors == [403, 404, 404, 404]


def test_offline_clips_review_links_and_escaping(sample):
    parts.main(["--pack"])
    offline = parts.OUT.read_text("utf8")
    doc = sample.read(parts.SITE / "manifest.json")
    assert json.loads(re.search(r'id="manifest">(.*?)</script>', offline).group(1)) == doc
    assert "片段0</script>" not in offline and "hidden content" not in offline
    assert "xiaodeng.parts.v1." in offline and "xiaodeng.mix.v1." not in offline
    assert 'src="./' not in offline and 'href="./' not in offline and 'data-track="vocal"' not in offline
    assert re.findall(r'<button data-track="(.*?)">', offline) == ["band", "mix", "back", "original"]
    assert len(doc["songs"]) == 8 and offline.count('id="audio/') == 48
    quick = {}
    for i, s in enumerate(doc["songs"]):
        assert [v["id"] for v in s["variants"]] == ["H", "J"]
        assert s["identical"] == []
        refs = {s["original"], s["back"]}
        for v in s["variants"]:
            for track in ("mix", "band"):
                assert v[track] == f"audio/{i}/{v['id']}_{track}.wav"
                refs.add(v[track])
        assert refs == {f"audio/{i}/{k}.wav" for k in parts.FILES}
        for ref in refs:
            content = base64.b64encode((parts.SITE / ref).read_bytes()).decode()
            assert f'id="{ref}">{content}</script>' in offline
        quick.update({i:v["at"] for v in s["review"] if v["focus"]})
    assert quick == {2:5.35, 3:15.11, 4:4.19, 5:3.37, 6:2.91}
    (parts.SITE / "audio/7/J_band.wav").write_bytes(b"changed")
    with pytest.raises(ValueError, match="J_band"):
        parts.pack()
    assert parts.OUT.read_text("utf8") == offline


@pytest.mark.parametrize("name", parts.FILES)
def test_levels_only_compared_within_a_group(sample, name):
    path = parts.BASE / "work/0/metrics.json"
    row = sample.read(path)
    check = row["checks"]["files"][name]
    check["lufs"] += .099
    path.write_text(json.dumps(row), "utf8")
    sample.song(0)
    check["lufs"] += .001
    path.write_text(json.dumps(row), "utf8")
    with pytest.raises(ValueError, match="0.1 LU"):
        sample.song(0)


def test_peaks_timeline_and_same_content(sample, monkeypatch):
    path = parts.BASE / "work/0/metrics.json"
    row = sample.read(path)
    checks = row["checks"]["files"]
    checks["orig"]["dbtp"] = .12
    path.write_text(json.dumps(row), "utf8")
    with pytest.raises(ValueError, match="电平"):
        sample.song(0)
    checks["orig"]["dbtp"] = -1.25
    for ref in ("H_mix", "orig"):
        shutil.copyfile(parts.SITE / ("audio/0/"+ref+".wav"), parts.SITE / "audio/0/J_mix.wav")
        checks["J_mix"] = checks[ref]
        path.write_text(json.dumps(row), "utf8")
        if ref == "H_mix":
            assert sample.song(0)["identical"] == ["mix"]
        else:
            with pytest.raises(ValueError, match="参考重复"):
                sample.song(0)
    monkeypatch.setattr(parts.sf, "info", lambda path: SimpleNamespace(
        frames=16*44100-1, samplerate=44100, channels=2, subtype="PCM_24"))
    with pytest.raises(ValueError, match="音轨"):
        sample.song(1)


@pytest.mark.skipif(not shutil.which("node"), reason="Node needed for player logic")
@pytest.mark.parametrize("initial", ["band", "mix"])
def test_switching_blindness_and_loop_share_clock(sample, initial):
    _, js = parts.templates()
    doc = json.dumps(dict(voice="小灯 E", songs=[sample.song(i) for i in parts.SONGS]))
    prelude = r"""
const assert=require("node:assert/strict");
const el=()=>({firstChild:{},lastChild:{},children:[{},{append(){}}],dataset:{},list:[],
  setAttribute(){},toggleAttribute(){},querySelector(){return this},getContext(){return this},
  append(b){this.list.push(b)},replaceChildren(){this.list=[]},
  clearRect(){},fillRect(){},setTransform(){},clientWidth:128,clientHeight:80});
const fields={};
const tabs=["band","mix","back","original"].map(track=>({...el(),dataset:{track},textContent:track}));
const document={getElementById:id=>fields[id]??=el(),createElement:el,addEventListener(){},
  querySelectorAll:s=>s==="[data-track]"?tabs:s.startsWith("#")?fields[s.split(" ")[0].slice(1)]?.list||[]:[]};
const window={devicePixelRatio:1,addEventListener(){}},localStorage={getItem(){},setItem(){}};
const history={replaceState(a,b,url){location.href=url.href}};
const initial="INITIAL";
const location={href:"http://127.0.0.1:17879/?song=4&at=8.78"+(initial==="mix" ? "&track=mix" : "")};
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
""".replace("INITIAL", initial)
    checks = r"""
manifest=SPEC;
fetchOK=async()=>({arrayBuffer:async()=>new ArrayBuffer(0)});
(async()=>{
  await setup();
  assert.ok(ready && Math.abs(lo-7.78)<.0001 && hi===lo+2);
  assert.equal(path(),"audio/3/H_"+initial+".wav");
  assert.equal(new URL(location.href).searchParams.get("at"),"8.78");
  await play();
  const common=group;
  assert.equal(group.nodes.size,6);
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
  fields.swap.onclick();playing("J_"+initial);
  key("i");playing("J_band");
  key("h");playing("H_band");
  key("g");playing("back");
  assert.ok(fields.settings.textContent.includes("原调"));
  key("g");playing("H_band");
  key("m");playing("H_mix");
  key("j");playing("J_mix");
  key("r");playing("orig");
  for(const text of [fields.now.textContent,fields.settings.textContent]){
    assert.ok(text.includes("原调") && !text.includes("半音"));
  }
  key("r");playing("J_mix");
  assert.ok(fields.settings.textContent.includes("+5 半音"));
  key("1");playing("H_mix");
  toggleBlind();playing("J_mix");
  key("h");playing("J_mix");
  key("x");playing("H_mix");
  key("i");playing("H_band");
  key("1");playing("J_band");
  vote(selected);toggleBlind();playing("J_band");
  assert.equal(entry.vote,"J");
  fields.near.onclick();assert.ok(Math.abs(lo-(here-1))<.0001);
  await fields.quick.list[4].onclick();
  assert.equal(path(),"audio/6/J_band.wav");
  assert.equal(new URL(location.href).searchParams.get("at"),"2.91");
  assert.equal(lo,2.91-1);
  assert.equal(hi,lo+2);
  assert.equal(group.nodes.size,6);
})().catch(e=>{console.error(e);process.exitCode=1});
""".replace("SPEC", doc)
    script = prelude + js[:js.index('fetchOK("./manifest.json").then')] + checks + "\n})();"
    result = subprocess.run([shutil.which("node"), "-"], input=script, encoding="utf8",
                            capture_output=True, timeout=12)
    assert result.returncode == 0, result.stderr
