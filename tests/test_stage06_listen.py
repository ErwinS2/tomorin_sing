import base64
import json
import re
import shutil
import subprocess
from types import SimpleNamespace

import pytest

from training import phase4_listen, stage06_listen as trial


def test_old_and_new_audio_paths_share_only_the_new_localhost_allowlist():
    old, new = phase4_listen.player(), trial.player()
    assert old.PORT == 17874 and new.PORT == 17876
    assert new.routes() == new.Player.allowed
    wavs = {k: p for k, (mime, p) in new.routes().items() if mime == "audio/wav"}
    assert len(wavs) == 128
    for i in range(8):
        for name in trial.FILES:
            route = f"/audio/{i}/{name}.wav"
            if name.startswith("E_"):
                assert wavs[route] == new.SITE / route[1:] and route not in old.routes()
            else:
                assert wavs[route] == old.routes()[route][1]
    errors = []
    request = SimpleNamespace(headers={"Host": "localhost:17874"}, path="/audio/7/E_mix.wav",
                              allowed=new.routes(), send_error=errors.append)
    new.Player.do_GET(request)
    request.headers["Host"] = "127.0.0.1:17876"
    for request.path in ("/audio/8/E_dry.wav", "/../work/0/metrics.json", "/%2e%2e/model.pt"):
        new.Player.do_HEAD(request)
    assert errors == [403,404,404,404]


@pytest.fixture
def packed(tmp_path, monkeypatch):
    for module, folder in ((phase4_listen, "old"), (trial, "new")):
        monkeypatch.setattr(module, "BASE", tmp_path / folder)
        monkeypatch.setattr(module, "SITE", tmp_path / folder / "site")
    monkeypatch.setattr(trial, "OUT", tmp_path / "out" / "compare.html")
    app = trial.player()
    monkeypatch.setattr(trial, "player", lambda: app)
    monkeypatch.setattr(trial.sf, "info", lambda path: SimpleNamespace(
        samplerate=44100, channels=2, subtype="PCM_24", frames=16*44100))

    def room(paths):
        assert set(paths) == set(trial.FILES)
        assert paths["D_mix"].is_relative_to(phase4_listen.SITE)
        assert paths["E_room"].is_relative_to(trial.SITE)
        return {k: [1. if i == 8 else .9 for i in range(31)] for k in trial.LABELS}

    monkeypatch.setattr(app, "room_table", room)
    for i in trial.SONGS:
        for module in (phase4_listen, trial):
            folder = module.SITE / "audio" / str(i)
            folder.mkdir(parents=True)
            files = {}
            for name in trial.FILES:
                if name.startswith("E_") != (module is trial):
                    continue
                path = folder / (name + ".wav")
                path.write_bytes(f"stub-{i}-{name}".encode())
                files[name] = dict(sha256=app.digest(path), lufs=-16., dbtp=-2.)
            row = dict(title=f"测试{i}</script>", artist="歌手", duration=16, start=200, pitch=5,
                       source="source", stems={"dry":"same"}, checks={"files":files},
                       review=[dict(offset_s=3.125, duration_s=.15, score=99)])
            work = module.BASE / "work" / str(i)
            work.mkdir(parents=True)
            (work / "metrics.json").write_text(json.dumps(row), encoding="utf8")
    trial.main(["--pack"])
    return app


def test_offline_markers_and_verification(packed):
    page = trial.OUT.read_text("utf8")
    doc = packed.read(trial.SITE / "manifest.json")
    assert json.loads(re.search(r'id="manifest">(.*?)</script>', page).group(1)) == doc
    assert page.count('id="audio/') == 128
    assert base64.b64encode(b"stub-7-E_room").decode() in page
    assert 'href="./' not in page and 'src="./' not in page
    assert "测试3</script>" not in page and "xiaodeng.phase4" not in page
    assert "四版" not in page and "1–4" not in page
    assert len(doc["songs"]) == 8 and doc["room"] == 8
    for s in doc["songs"]:
        assert [v["id"] for v in s["variants"]] == list("DEABC")
        assert all("score" not in spot for spot in s["review"])
        assert all(len(v["gains"]) == 31 and v["gains"][8] == 1 for v in s["variants"])
    assert [s["at"] for s in doc["songs"][3]["review"] if s["focus"]] == [4.69,8.78,15.11]
    assert [s["at"] for s in doc["songs"][7]["review"]] == [3.16,13.61]
    assert not (trial.SITE / "audio/7/D_dry.wav").exists()
    for path in (trial.SITE / "audio/7/E_dry.wav", phase4_listen.SITE / "audio/7/D_room.wav"):
        good = path.read_bytes()
        path.write_bytes(b"changed")
        with pytest.raises(ValueError, match=path.stem):
            trial.pack()
        assert page == trial.OUT.read_text("utf8")
        path.write_bytes(good)


def test_incompatible_context_or_levels_rejected(packed):
    path = trial.BASE / "work/2/metrics.json"
    raw = packed.read(path)
    for bad in (dict(pitch=4), dict(source="other"), dict(stems={}), dict(start=203)):
        path.write_text(json.dumps(dict(raw, **bad)), encoding="utf8")
        with pytest.raises(ValueError, match="新旧选段"):
            packed.song(2)
    raw["checks"]["files"]["E_mix"]["lufs"] = -13.
    path.write_text(json.dumps(raw), encoding="utf8")
    with pytest.raises(ValueError, match="未等响"):
        packed.song(2)


@pytest.mark.skipif(not shutil.which("node"), reason="Node required for Web Audio controls")
def test_sync_pair_blind_history_review_links_and_room(packed):
    _, js = trial.templates()
    config = (trial.SITE / "manifest.json").read_text("utf8")
    setup = r"""
const assert = require("node:assert/strict");
const element = () => ({firstChild:{}, lastChild:{}, children:[{},{append(){}}], dataset:{},value:0,
  setAttribute(){},toggleAttribute(){},querySelector(){return this},getContext(){return this},
  append(b){(this.list??=[]).push(b)},replaceChildren(){this.list=[]},
  clearRect(){},fillRect(){},setTransform(){},clientWidth:120,clientHeight:80});
const fields = {};
const document = {getElementById:id=>fields[id]??=element(),createElement:element,addEventListener(){},
  querySelectorAll:s=>s.startsWith("#")?fields[s.split(" ")[0].slice(1)]?.list||[]:[]};
const window = {devicePixelRatio:1,addEventListener(){}}, history = {replaceState(){}};
const location={href:"http://localhost:17876/?song="+encodeURIComponent("测试3</script>")+"&at=8.78"};
const localStorage={getItem(){return null},setItem(){}};
class ResizeObserver {observe(){}}
const requestAnimationFrame=()=>0, cancelAnimationFrame=()=>{};
const buffer = (n=16000) => {
  const data = new Float32Array(n).fill(.5);
  return {duration:n/1000,numberOfChannels:1,sampleRate:1000,getChannelData:()=>data};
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
  assert.equal(path(),"audio/3/D_dry.wav");
  assert.ok(Math.abs(lo-7.78)<.0001 && hi===lo+2);
  assert.equal(fields.quick.list.length,5);
  await play();
  const same=group;
  assert.equal(group.nodes.size,16);
  for(const {source} of group.nodes.values()){
    assert.equal(source.when,group.start);
    assert.equal(source.buffer.duration,2);
    assert.equal(source.buffer.getChannelData(0)[0],0);
    assert.equal(source.buffer.getChannelData(0)[100],.5);
  }
  ctx.currentTime=group.start+.4;
  const here=position();
  const key=k=>keys({key:k,target:{tagName:"BODY"},preventDefault(){}});
  key("e");
  assert.equal(path(),"audio/3/E_dry.wav");
  key("v");
  assert.equal(path(),"audio/3/E_mix.wav");
  room=16; updateRoom();
  assert.equal(amplitude("audio/3/E_room.wav"),.9);
  assert.equal(amplitude("audio/3/D_room.wav"),0);
  key("r"); assert.equal(path(),"audio/3/orig.wav"); key("r");
  assert.equal(group,same);
  assert.equal(position(),here);
  toggleBlind();
  assert.deepEqual(entry.order,["E","D","A","B","C"]);
  assert.equal(fields.versions.list.filter(b=>!b.hidden).length,2);
  assert.equal(roomLevel(),8);
  key("5"); key("d"); assert.equal(selected,"E");
  key("2"); assert.equal(selected,"D");
  vote(selected);
  toggleBlind();
  assert.equal(selected,"D");
  assert.equal(entry.vote,"D");
  key("5"); assert.equal(selected,"C");
  key("e");
  await fields.quick.list[4].onclick();
  assert.equal(path(),"audio/7/E_mix.wav");
  assert.equal(lo,12.61);
  assert.equal(hi,14.61);
  assert.equal(group.nodes.size,16);
})().catch(e=>{console.error(e);process.exitCode=1});
""".replace("SPEC", config)
    run = setup + js[:js.index('fetchOK("./manifest.json").then')] + probe + "\n})();"
    result = subprocess.run([shutil.which("node"), "-"], input=run, encoding="utf8",
                            capture_output=True, timeout=12)
    assert result.returncode == 0, result.stderr
