"""D+3, D preview and trained phase 4 share one guide and seeded synthesis path."""
import numpy as np
from cover import voice, performance_infer as perf, onset_guard
from cover.performance import Controls
from cover.articulation import AttackRetrieval


def trained_bundle(path,index,device,rate=.52,*,shared=None):
    net,sr=perf.load_trained(path,device)
    if shared is None:
        encoder=voice.load_hubert(device)
        retrieval=voice.Retrieval(index) if rate else None
    else:
        encoder,_,_,retrieval=shared
    return encoder,net,sr,retrieval


def synthesize(x,pitch,cuts,plan,device,rate,guide,progress,*,loaded,protect=False,
               controls=Controls(),feature_cache=None):
    """Return mono volume-ridden voice, before body EQ, compression and reverb."""
    adapter=None
    if protect and rate:
        adapter=AttackRetrieval(loaded[3],x,pitch,cuts)
        loaded=(*loaded[:3],adapter)
    raw=perf.convert(x,pitch,cuts,plan,device,rate,len(guide),progress,loaded=loaded,
                     controls=controls,feature_cache=feature_cache)
    if adapter is not None:
        plan["articulation"]=adapter.finish()
    y=perf.ride(guide,raw,controls)
    if protect:
        y,plan["onset_guard"]=onset_guard.process(y,guide,pitch)
    if not np.isfinite(y).all():
        raise FloatingPointError("非有限歌声")
    return y
