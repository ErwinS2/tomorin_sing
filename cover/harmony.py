"""Convert backing singers independently of the main performance.

Use the already separated wet vocal pair. Keep the stereo evidence in the two
guides. Never mix the old voice into the output or synthesize a duplicate when
the only candidate is leakage of the lead.
"""
import numpy as np
from scipy.ndimage import maximum_filter1d, minimum_filter1d
from cover import audio, production as p

HOP = audio.SR//100


def _runs(mask):
    return np.flatnonzero(np.diff(np.r_[False,mask,False])).reshape(-1,2)


def _mean(z):
    return np.pad(z,(0,-len(z)%HOP)).reshape(-1,HOP).mean(axis=1)


def _power(stereo):
    return _mean(np.mean(stereo*stereo,axis=1))


def activity(residual, lead):
    """Use relative energy and short-window coherence, prior to normalization."""
    a, b = _power(residual), _power(lead)
    dot = _mean(np.mean(residual*lead,axis=1))
    coherence = abs(p.smooth(dot,5))/(np.sqrt(p.smooth(a,5)*p.smooth(b,5))+1.e-12)
    orig = np.sqrt(p.smooth(b,4))
    level = np.sqrt(p.smooth(a,4))
    floor = max(float(np.percentile(orig,95)), float(orig.max())*.22,
                float(level.max())*.15,1.e-4)
    db = p.db(level/floor)
    free = (coherence < .84) | (orig < level*.16)
    core = (db > -34.) & (level > .095*orig) & free
    # Require sustained evidence. Do not gate individual consonants on pitch.
    core = minimum_filter1d(maximum_filter1d(core, 11),11)
    for a0,b0 in _runs(core):
        if b0-a0 < 18:
            core[a0:b0] = False
    support = maximum_filter1d(core,47)
    tail = np.clip((db+54.)/17.,0.,1.)
    leak = np.where(orig < level*.16,1.,np.clip((.98-coherence)/.17,0.,1.))
    gate = p.smooth(support*maximum_filter1d(tail,9)*p.smooth(leak,4),2.5).clip(0.,1.)
    return core, gate, dict(active_s=round(int(core.sum())/100,2),
                            leakage_s=round(int(((db>-34.) & ~free).sum())/100,2),
                            candidates=[[float(a/100),float(b/100)] for a,b in _runs(core)])


def _pack(x, core):
    # Give each phrase context, remove only long runs of silence before RVC.
    islands = maximum_filter1d(core,141)
    mapping, chunks = [], []
    gap = np.zeros((HOP*40,2),dtype="f")
    at = 0
    for start,end in _runs(islands):
        a,b = int(start*HOP),min(len(x), int(end*HOP))
        mapping.append((a,b,at))
        chunks.extend([x[a:b],gap])
        at += b-a+len(gap)
    return np.concatenate(chunks), mapping


def _level(y, src):
    # Match the source's musical dynamics without copying its phase or spectrum.
    ref, syn = (np.sqrt(p.smooth(audio.rms10(z)**2,6.)) for z in (src,y))
    alive = (ref>ref.max()*.055) & (syn>syn.max()*.035)
    if not alive.any():
        return np.zeros_like(y)
    ratio = float(np.clip(np.median(ref[alive]/syn[alive]), .0001, 20.))
    local = p.db((ref+.006*ref.max())/(syn*ratio+.006*ref.max()))
    db = p.smooth(np.clip(local*.78,-15.,5.), 4.)
    gate = p.smooth(np.clip((p.db(ref/ref.max())+52.)/19.,0.,1.), 2.)
    return p.apply_frames(y, ratio*gate*10**(db/20))


def _image(stereo, src):
    """Scale side energy slowly. Never put a different pitch into a time delay."""
    def mid_side(z):
        return .5*(z[:,0]+z[:,1]), .5*(z[:,0]-z[:,1])
    def ratio(m,s):
        a,b = [np.sqrt(p.smooth(audio.rms10(z)**2,15.)) for z in (m,s)]
        return p.db((b+.005*a.max()+1e-8)/(a+.005*a.max()+1e-8))
    mid,side = mid_side(stereo)
    current = ratio(mid,side)
    target = np.clip(ratio(*mid_side(src)), -21., -.65)
    correction = p.smooth(np.clip((target-current)*.86, -12., 2.), 7.)
    delta = p.apply_frames(side,10**(correction/20)-1.)
    return stereo+np.column_stack((delta,-delta))


def convert(vocals, lead, steps, device, *, preset="stage15", post=0, formant=0.,
            noise_scale=.66666, progress=None):
    if vocals.shape!=lead.shape or vocals.ndim!=2 or vocals.shape[1]!=2 or not len(vocals):
        raise ValueError("和声与主唱必须在同一立体声时间轴")
    from cover import v1_infer
    if not np.isfinite(vocals).all() or not np.isfinite(lead).all() or preset not in v1_infer.VOICES:
        raise ValueError("和声信号或音色无效")
    h = (vocals-lead).astype("f",copy=False)
    core,gate,info = activity(h,lead)
    info.update(semitones=int(steps), original_injection=False, lanes=[], converted=False)
    blank = np.zeros_like(h)
    if not np.any(core):
        info["reason"]="未检测到独立和声，跳过主唱残留"
        return blank, info
    from cover import voice
    from training import thermal
    audio_in, spans = _pack(p.apply_frames(h,gate),core)
    del h
    power = np.mean(audio_in**2,dtype=np.float64)
    side = .5*(audio_in[:,0]-audio_in[:,1])
    wide = np.mean(side**2,dtype=np.float64)>.027*power
    info.update(stereo=bool(wide), packed_seconds=round(len(audio_in)/audio.SR,3))
    lanes = [audio_in[:,0],audio_in[:,1]] if wide else [audio_in.mean(1)]
    output = []
    tracks = []
    for j, src in enumerate(lanes):
        def skip(why):
            output.append(np.zeros_like(src))
            info["lanes"].append(dict(lane=j, reason=why, voiced_s=0.))
        if np.mean(src**2,dtype=np.float64) < 1.e-5*power:
            skip("声道接近静音")
            continue
        ref = np.repeat(src[:,None],2,axis=1)
        if device=="cuda":
            thermal.pause_if_hot(block=True)
        try:
            x,hz,cuts,plan=voice.analyze(ref,device,int(steps))
        except ValueError as ex:
            if not str(ex).startswith(("可识别的有音高人声不足","分离的人声接近静音")):
                raise
            skip("可识别和声不足")
            continue
        voice.clean()
        plan.update(rvc_semitones=int(steps-post), vocal_post_semitones=int(post),
                    phrasing=False, retrieval_mode="base", synthesis_seed=2026, noise_scale=noise_scale)
        def update(done,total):
            if device=="cuda":
                thermal.pause_if_hot(block=True)
            if progress:
                progress((j+done/total)/len(lanes), f"和声声道 {j+1}/{len(lanes)} · {done}/{total}")
        y = v1_infer.synthesize(preset,x,hz,cuts,plan,device,.52,ref,update)
        if post:
            y=audio.shift_solo(y,post)
        if formant:
            from cover.formant import shift_formants
            y=shift_formants(y,formant,audio.SR)
        output.append(_level(y, src))
        tracks.append(hz)
        info["lanes"].append(dict(lane=j, voiced_s=plan["voiced_seconds"],
            chunks=len(cuts)-1, shifted_hz=plan["output_hz_p10_median_p90_estimate"],
            model=plan["architecture"]["weights"], index_rate=plan["index_rate"]))
        del x,y,ref
        voice.clean()
    if not tracks:
        info["reason"]="未找到可辨音高的和声"
        return blank,info
    if len(tracks)==2:
        a,b=tracks
        diff=abs(1200*np.log2(np.maximum(a,1.)/np.maximum(b,1.)))
        info["divergent_pitch_s"]=float(np.sum((a>0)&(b>0)&(diff>95))/100)
    pair = _image(np.column_stack(output),audio_in) if wide else np.repeat(output[0][:,None],2,axis=1)
    for a,b,off in spans:
        blank[a:b] = pair[off:off+b-a]
    y=p.apply_frames(blank,gate)
    if not np.isfinite(y).all() or not np.any(y):
        raise ValueError("独立和声输出异常")
    # Keep stereo level intact even when a narrow guide required side reduction.
    level_db=10*np.log10(np.mean(y*y,dtype=np.float64)/power*len(y)/len(pair))
    gain=float(np.clip(-level_db,-5.,4.))
    y *= np.float32(audio.gain(gain))
    info.update(converted=True, match_db=gain, relative_db=float(level_db+gain))
    return y,info
