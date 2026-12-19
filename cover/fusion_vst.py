"""Isolated VST3 finishing stage for the H mix. No preset files are written."""
import json
from pathlib import Path
import sys

import numpy as np

from cover import fusion as f
from cover.studio_plugins import PATHS, ROOT, SR, validate

FX = {
    "Pro-Q 4":ROOT/"FabFilter/FabFilter Pro-Q 4.vst3",
    "Saturn 2":ROOT/"FabFilter/FabFilter Saturn 2.vst3",
    "ValhallaVintageVerb":ROOT/"ValhallaDSP/ValhallaVintageVerb.vst3",
    "Pro-C 2":PATHS["Pro-C 2"]
}


class Inserts(f.Native):
    def __init__(self):
        self.settings={}
        self.plugins=[]
        self.errors=[]
        self.room=None

    def load(self,name,options):
        from pedalboard import load_plugin
        if not FX[name].is_file():
            raise FileNotFoundError("找不到 "+name)
        plugin=load_plugin(str(FX[name]),initialization_timeout=.5)
        for key,value in options.items():
            setattr(plugin,key,value)
        return plugin

    def process(self,x,name,options,*,space=False,glue=False):
        plug=self.room if space and self.room is not None else self.load(name,options)
        actual={k:str(getattr(plug,k)).strip() for k in options}
        stereo=np.tile(x,(2,1)) if x.ndim==1 else np.ascontiguousarray(x.T)
        padded=np.pad(stereo,((0,0),(SR//2,SR)))
        y=plug.process(padded.copy(),SR,buffer_size=2048,reset=True)
        validate(padded,y,"ValhallaPlate" if space else name)
        out=y[:,SR//2:SR//2+len(x)].T.copy()
        if not space and abs(out).max()<1e-9:
            raise ValueError("空返回")
        if space:
            self.room=plug
        self.settings[name+(" · 总线" if glue else "")]=actual
        if name not in self.plugins:
            self.plugins.append(name)
        return out if space or x.ndim==2 else out[:,0].copy()

    def fallback(self,name,exc):
        self.errors.append(name+" 已切换至内置处理。"+str(exc)[:130])

    def tone(self,x):
        settings={}
        for j,hz,gain,q,depth in ((1,3350,-.20,1.40,-1.1),(2,475,.26,1.12,-.70)):
            controls=dict(used="Used",enabled=True,shape="Bell",frequency=hz,gain=gain,q=q,
                          dynamic_range=depth,dynamics_enabled="Dynamics Enabled",
                          dynamics_auto="Dynamics Auto",external_side_chain=False)
            settings.update({"band_"+str(j)+"_"+k:v for k,v in controls.items()})
        try:
            return self.process(x,"Pro-Q 4",settings)
        except Exception as exc:
            self.fallback("Pro-Q 4",exc)
            return super().tone(x)

    def tape(self,x):
        if f.power(x)<1.e-12:
            return x
        try:
            return self.process(x,"Saturn 2",dict(high_quality_mode="Superb",
                band_1_style="Warm Tape",band_1_drive=28.,mix=29.))
        except Exception as exc:
            self.fallback("Saturn 2",exc)
            return super().tape(x)

    def space(self,x,spec):
        settings=dict(colormode="now",reverbmode="Ambience",mix=100.,predelay=spec["pre_ms"],
                      decay=f'{spec["decay"]:.2f} s',size=38.+18.*spec["width"],attack=8.,
                      moddepth=0.,lowcut=200.,highcut=7600.,bassmult=.85,highshelf=-5.,highfreq=6000.)
        try:
            return self.process(x,"ValhallaVintageVerb",settings,space=True)
        except Exception as exc:
            self.fallback("ValhallaVintageVerb",exc)
            return super().space(x,spec)

    def glue(self,x,threshold):
        settings=dict(style="Clean",auto_gain=False,ratio="1.35:1",range=.90,attack=30.,
                      release=145.,knee=6.,threshold=threshold,stereo_link="100%",
                      side_chain_expert_mode=True,side_chain_low_enabled=True,
                      side_chain_low_frequency=85.,mix=100.)
        try:
            y=self.process(x,"Pro-C 2",settings,glue=True)
            return f.print_bus_gain(x,y)
        except Exception as exc:
            self.settings.pop("Pro-C 2 · 总线",None)
            if "Pro-C 2" in self.plugins:
                self.plugins.remove("Pro-C 2")
            self.fallback("Pro-C 2 总线",exc)
            return super().glue(x,threshold)


def run(folder):
    spec=json.loads((folder/"cfg.json").read_text("utf8"))
    args=[np.load(folder/(k+".npy"),mmap_mode="r",allow_pickle=False) for k in ("v","late","music","ride")]
    fx=Inserts()
    direct,wet,back,info=f.finish(*args,spec,fx)
    for key,data in zip(("direct","wet","back"),(direct,wet,back)):
        np.save(folder/(key+".npy"),np.asarray(data,dtype="f"),allow_pickle=False)
    info.update(plugins=fx.plugins,settings=fx.settings,errors=fx.errors)
    (folder/"result.json").write_text(json.dumps(info,allow_nan=False,ensure_ascii=False),"utf8")


if __name__=="__main__":
    run(Path(sys.argv[1]))
