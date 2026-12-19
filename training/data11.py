"""G training corpus and deterministic curriculum on the signed dataset 10.

No writes to the original dataset, historical weights or previous training code.
The rehearsal bank and the FAISS inference index contain real audio only.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory

import numpy as np
import torch

from assets import ROOT, digest
from training import attack_sampler as attacks, data07, engine, features10 as f10
from training import performance_train as pt, p0_holdout as p0
from training.window_history import WindowHistory

HOME = ROOT/"训练记录/架构11/数据"
INDEX = f10.HOME/"voice.index"
PLAN = f10.HOME/"特征/plan.json"
MANIFEST = HOME/"核验.json"
NEIGHBORS = HOME/"跨曲.npy"
STRENGTH = HOME/"强度.npy"
KINDS = ("real", "ai", "synthetic")
SEED, DRAWS, EPOCHS, BATCH = 2026, 255, 30, 3
# Epoch range, then percentages of decoder draws. No waveform time rescaling.
STAGES = ((1,6,(80,15,5)), (7,24,(65,23,12)), (25,30,(85,10,5)))
EXPECTED = dict(selection_sha256="fda488b21fbf7be718b21160f75cc06cff529dc2467932cf798b7be585428c10",
                plan_sha256="6ffd8d546206fd78ac19137db556f450927090bcbf8c68582d4bc330b8956329",
                index_sha256="15b1860b43d2aa11e8299b6f42b463f6d63b59f181dc8ae4459ea2b093cde33b",
                clips=253, frames=77820, vectors=26062, retrieval="real_only")
SONGS = (("搁浅","输入/周杰伦-搁浅.m4a","BV1Xy356ZEDp",
          "4e1ff707253057ea2f75ddcf8b423cb82fb805de3a55dcdfafeea670062263e1"),
         ("普通朋友","输入/慢情歌对照/陶喆 - 普通朋友.m4a","BV1rm4y1G7R2",
          "f069364580a09d322410b472883cd71f0baf4e4d8698bf1e808ff86f293020d5"))


def require(valid, message):
    if not valid:
        raise ValueError(message)


def identity(row):
    """Collapse known edition aliases, whole BVs and original pre-cleaning media."""
    keys = p0.identifiers(row)
    source = row.get("source", {})
    if source:
        keys.update(p0.identifiers(source))
        for key in ("pcm_sha256", "guide_sha256", "previous_sha256"):
            if source.get(key):
                keys.add(("同源或同文件", source[key].lower()))
    return keys


def check_holdout(rows):
    refs, previous = data07.reserved()
    songs = []
    for title, path, bvid, sha in SONGS:
        require(digest(ROOT/path) == sha, "整曲源文件变动 "+title)
        songs.append(dict(title=title, path=path, bvid=bvid, sha256=sha))
    protected = p0.occupied(refs+previous+songs)
    for row in rows:
        require(not protected.intersection(identity(row)), "与留出录音或整曲对照重合 "+row["id"])
    return songs


def review():
    result = f10.verify()
    require(all(result[k] == v for k,v in EXPECTED.items()), "数据集 10 快照不符")
    rows = f10.read(PLAN)
    require(Counter(x["kind"] for x in rows) == dict(real=174, ai=53, synthetic=26),
            "训练来源或片段数异常")
    require(all((r["kind"]=="real") == r["retrieval"] and r["split"]=="train"
                and r["clip"] == r["id"]+".npz" for r in rows), "检索资格异常")
    return rows, check_holdout(rows)


def _rows(rows):
    # Ordering puts all real vectors first, in exactly the same order as the FAISS index.
    ordered = sorted(rows,key=lambda x:(x["kind"]!="real", x["id"]))
    return {PLAN.parent/"train"/x["clip"]:dict(x, spots=x.get("spots", [])) for x in ordered}


def _layout(rows):
    start = 0
    spans, owners = {}, []
    keys = []
    for i, (p, row) in enumerate(rows.items()):
        keys.append(identity(row))
        n = (row["frames"]+1)//2
        spans[p] = slice(start,start+n)
        owners.extend([i]*n)
        start += n
    allowed = np.array([[r["kind"]=="real" and not bool(a&b)
                         for b,r in zip(keys,rows.values(),strict=True)] for a in keys], bool)
    return spans, np.asarray(owners), allowed


def _neighbors(bank, owner, allowed, nreal):
    """Exact top 8 on *allowed* real rows, including AI queries; index order is preserved."""
    require(np.all(allowed[:,owner[:nreal]].sum(axis=1)>=data07.K), "跨曲真人检索库不足")
    q = torch.from_numpy(bank)
    norm = q.square().sum(1)
    permit = torch.from_numpy(allowed[:,owner[:nreal]])
    owner = torch.from_numpy(owner)
    items = []
    for a in range(0,len(bank),256):
        sl = slice(a,a+256)
        dist = torch.addmm(norm[sl,None]+norm[None,:nreal], q[sl], q[:nreal].T, alpha=-2.)
        dist.masked_fill_(~permit[owner[sl]],torch.inf)
        items.append(dist.topk(data07.K,dim=1,largest=False).indices.numpy().astype("i"))
    return np.concatenate(items)


def prepare():
    rows, songs = review()
    work = _rows(rows)
    cache = engine._ClipCache(400)
    spans, owner, allowed = _layout(work)
    bank, strength, _, _, _ = data07._layout(list(work), work, cache)
    import faiss
    idx = faiss.deserialize_index(np.fromfile(INDEX, dtype="uint8"))
    n = EXPECTED["vectors"]
    require(isinstance(idx,faiss.IndexFlatL2) and idx.ntotal==n and idx.d==768
            and np.array_equal(idx.reconstruct_n(0,n),bank[:n]), "检索库顺序不一致")
    print("准备跨曲扰动",bank.shape,n,flush=True)
    ids = _neighbors(bank,owner,allowed,n)
    require(int(ids.max())<n, "检索来源含 AI")
    data07._match(bank,ids,owner,allowed)
    HOME.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=HOME) as root:
        folder = Path(root)
        np.save(folder/NEIGHBORS.name,ids,allow_pickle=False)
        np.save(folder/STRENGTH.name,strength,allow_pickle=False)
        info = dict(dataset=EXPECTED,songs=songs,queries=len(bank),worklist=[p.name for p in work],
                    retrieval=dict(queries=len(bank), rate=data07.RATE, bypass=data07.BYPASS,
                                   k=data07.K, vectors=n, index=digest(INDEX),
                                   neighbors=digest(folder/NEIGHBORS.name),
                                   strength=digest(folder/STRENGTH.name),
                                   pairs=int(ids.size),allowed_clip_pairs=int(allowed.sum()),
                                   min_rate=float(strength.min()),mean_rate=float(strength.mean())))
        f10.write(folder/MANIFEST.name,info)
        (folder/"READY").write_text(digest(folder/MANIFEST.name), "ascii")
        for p in (NEIGHBORS,STRENGTH,MANIFEST,HOME/"READY"):
            if p.exists():
                require(digest(p)==digest(folder/p.name),"已有不同的跨曲快照，拒绝覆盖")
        for p in (NEIGHBORS,STRENGTH,MANIFEST,HOME/"READY"):
            if not p.exists():
                (folder/p.name).rename(p)
    print(info["retrieval"],flush=True)


def risks(r):
    """Quality concerns reduce repeat frequency; no initial screening decision is reversed."""
    reasons = []
    if r["kind"] != "real":
        if r["before"]["voiced_s"]-r["after"]["voiced_s"] >= .15:
            reasons.append("净化后有声减少")
        if r["signal"]["active_db"] < -.8:
            reasons.append("有效声能下降")
        if r.get("guide_pitch_hit",100) < 90.:
            reasons.append("合成音高偏差")
    return reasons


def quotas(epoch, real_only=False):
    """Cumulative rounding limits drift; all arms see exactly 255 draws per epoch."""
    require(isinstance(epoch,int) and 1<=epoch<=EPOCHS,"训练轮数超界")
    if real_only:
        return (DRAWS,0,0)
    first, _, weights = next(x for x in STAGES if x[0]<=epoch<=x[1])
    def cumulative(n):
        a, c = (round(n*DRAWS*w/100) for w in (weights[0],weights[2]))
        return a, n*DRAWS-a-c, c
    n = epoch-first
    return tuple(a-b for a,b in zip(cumulative(n+1),cumulative(n)))


def schedule(rows, real_only=False):
    import heapq
    queues = {kind:[] for kind in KINDS}
    counts = Counter()
    costs = {p:(5 if risks(r) else 4) for p,r in rows.items()}
    rng = random.Random(SEED)
    for p,r in rows.items():
        heapq.heappush(queues[r["kind"]],(0,rng.random(),p))
    epochs = []
    for epoch in range(1,EPOCHS+1):
        batch = []
        for kind, target in zip(KINDS,quotas(epoch,real_only),strict=True):
            pool = queues[kind]
            require(target==0 or len(pool)>BATCH,"训练分组过小")
            for _ in range(target):
                _,_,p = heapq.heappop(pool)
                batch.append(p)
                counts[p]+=1
                heapq.heappush(pool,(costs[p]*counts[p],rng.random(),p))
        # Preserve the sampling quota while avoiding repeated examples in a minibatch.
        for _ in range(200):
            rng.shuffle(batch)
            if all(len(set(batch[j:j+BATCH]))==BATCH for j in range(0,len(batch),BATCH)):
                break
        else:
            raise ValueError("批次内存在重复片段")
        epochs.append(batch)
    require(all(counts[p]>=attacks.EPOCHS for p in rows),"计划覆盖不足 20 次")
    return epochs


def light_evidence(row, hz):
    """Proxy-only positive evidence. Unknown frames must not force a modal-voice target."""
    out = np.zeros_like(hz, dtype="f")
    conf = row["after"]["falsetto_confidence"]
    strength = {"moderate_proxy":.85,"weak_proxy":.55,"none":0.}[conf]
    for span in row["light_spans"]:
        i,j = (round(span[k]*100) for k in ("start_s","end_s"))
        require(0<=i<j<=len(hz) and strength>0, "假声标注越界")
        ref = span["median_hz"]
        fraction = min(1., span["evidence_s"] / span["duration_s"])
        good = (hz[i:j]>=392.) & (np.abs(hz[i:j]/ref-1)<.20)
        out[i:j] = good * (strength * fraction)
    return out


class _Context:
    def __init__(self, rows):
        self.tracks = len(set(r["source_sha256"] for r in rows.values()))
        self.cues = {}
        for p,r in rows.items():
            with np.load(p,allow_pickle=False) as z:
                self.cues[p] = z["cues"]

    def get(self, p):
        return self.cues[p]

    def summary(self):
        return dict(clips=len(self.cues), local=len(self.cues), extended=0,
                    tracks=self.tracks, left_frames=0, right_frames=0)


class Corpus(pt.Corpus):
    draws = DRAWS

    def __init__(self, real_only=False):
        rows, songs = review()
        self.real_only = bool(real_only)
        self.label_sha = digest(PLAN)
        info = f10.read(MANIFEST)
        full = _rows(rows)
        require(digest(MANIFEST)==(HOME/"READY").read_text("ascii") and info["dataset"]==EXPECTED
                and info["songs"]==songs and info["worklist"]==[p.name for p in full],
                "跨曲快照与发布清单不符")
        self.retrieval = info["retrieval"]
        require(digest(INDEX)==self.retrieval["index"] and digest(NEIGHBORS)==self.retrieval["neighbors"]
                and digest(STRENGTH)==self.retrieval["strength"], "跨曲检索或强度发生变化")
        self.rows = {p:r for p,r in full.items() if not real_only or r["kind"]=="real"}
        self.files = list(self.rows)
        self.songs = {p:p0.song_key(r["title"]) for p,r in self.rows.items()}
        self.groups = {p:r["source_sha256"] for p,r in self.rows.items()}
        self.context = _Context(self.rows)
        self.clips = engine._ClipCache(400)
        self._light = {p:torch.from_numpy(light_evidence(r,self.clips.get(p)[1])) for p,r in self.rows.items()}
        self._orders = schedule(self.rows,self.real_only)
        spans,owner,allowed = _layout(self.rows)
        bank = np.concatenate([self.clips.get(p)[2][::2] for p in self.files])
        ids = np.load(NEIGHBORS,allow_pickle=False)[:len(bank)]
        strength = np.load(STRENGTH,allow_pickle=False)[:len(bank)]
        require(ids.max()<EXPECTED["vectors"] and strength.shape==(len(bank),)
                and np.isfinite(strength).all() and (strength>=0).all()
                and (strength<=data07.RATE).all(), "检索范围或强度异常")
        delta = data07._match(bank,ids,owner,allowed)*strength[:,None]
        self.delta = {p:torch.from_numpy(delta[sl]) for p,sl in spans.items()}

    def order(self, epoch):
        require(1<=epoch<=EPOCHS,"训练轮数超界")
        return self._orders[epoch-1].copy()

    def falsetto(self, paths, batch):
        hints = torch.nn.utils.rnn.pad_sequence([self._light[p] for p in paths], batch_first=True)
        require(hints.shape==batch.hz.shape, "假声时标不符")
        return hints.to(batch.hz)


def configuration(data):
    schedule_sha = hashlib.sha256(json.dumps([[p.name for p in order] for order in data._orders],
                                             separators=(",",":")).encode()).hexdigest()
    return dict(signature=engine._signature(data.files),index=digest(INDEX),labels=data.label_sha,
                context=data.context.summary(),audit=digest(MANIFEST),clips=len(data.files),
                retrieval11=data.retrieval, data10=EXPECTED, draws=data.draws, real_only=data.real_only,
                schedule_sha256=schedule_sha)


def _attack_clip(r, wave, hz):
    c = attacks._Clip(r,wave,hz)
    # Add one complete high/light nucleus per marked span when compatible with
    # the previously guaranteed 20-draw onset and whole-waveform coverage.
    for key,label in (("light_spans","假声倾向"),("high_spans","清晰高音")):
        for s in r[key]:
            a,b = round(100*s["start_s"]),round(100*s["end_s"])
            require(0<=a<b<=len(hz), "声区标记超出片段")
            middle = (a+b)//2
            a,b = max(a,middle-24),min(b,middle+24)
            lo = np.r_[c.lo,max(0,b-attacks.SIZE)]
            hi = np.r_[c.hi,min(a,len(hz)-attacks.SIZE)]
            demand = np.r_[c.target,1]
            if len(attacks._minimum(lo,hi,demand)) <= attacks.EPOCHS:
                c.lo,c.hi,c.target = lo,hi,demand
                c.events.append(attacks.Event(label,a,b,1))
    return c


class AttackSampler(attacks.AttackSampler):
    """Same original 80-frame selection logic with G's independent source policy."""
    def __init__(self,data,state=None):
        WindowHistory.__init__(self,attacks.SIZE,state)
        self.paths = set(data.files)
        require(self.paths==data.rows.keys() and len(self.paths)==len(data.files),"训练清单异常")
        self.clips = {}
        for p,r in data.rows.items():
            require(r["split"]=="train" and r["kind"] in KINDS and p.name==r["clip"]
                    and (not data.real_only or r["kind"]=="real"),"未入选本组的片段")
            wave,hz,_ = data.clips.get(p)
            self.clips[p.name] = _attack_clip(r,wave,hz)
        for name,tracks in self.rows.items():
            require(name in self.clips and tracks.shape==(2,self.clips[name].length)
                    and tracks.dtype==np.int32 and tracks[0].sum()==tracks[1].sum(),"裁窗断点不符")
            for t in tracks:
                if t.any():
                    attacks.coverage.recover_starts(t,attacks.SIZE,int(t.sum())//attacks.SIZE)


def summarize(sampler, history):
    events = defaultdict(list)
    unique = 0
    for name, clip in sampler.clips.items():
        t = history.rows[name][0]
        starts = attacks.coverage.recover_starts(t,attacks.SIZE,int(t.sum())//attacks.SIZE)
        unique += len(np.unique(starts))
        for ev in clip.events:
            events[ev.label].append((attacks.coverage.hits(starts,attacks.SIZE,ev.start,ev.end),ev.target))
    labels = {k:dict(total=len(v), covered=sum(n>0 for n,_ in v), twice=sum(n>=2 for n,_ in v),
                     target_met=sum(n>=target for n,target in v), hits=sum(n for n,_ in v))
              for k,v in sorted(events.items())}
    return dict(**history.summary(),distinct_starts=unique,events=labels)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare",action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.prepare:
        prepare()
    data = Corpus()
    AttackSampler(data)
    print(json.dumps(configuration(data),ensure_ascii=False,indent=2))
