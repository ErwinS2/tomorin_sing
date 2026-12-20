"""Short-lived VST3 process. Do not share delay buffers between stereo stems."""
import json
from pathlib import Path
import sys

import numpy as np

from cover import ensemble, fusion_vst, studio_plugins


class Inserts(fusion_vst.Inserts):
    def __init__(self):
        super().__init__()
        self.rooms = []
        self.plates = []

    def tone(self, x):
        return super().tone(x, bands=((1, 3450, -.12, 1.32, -1.35),
                                      (2, 410, .16, 1.04, -.8),
                                      (3, 5920, 0., 1.65, -.78)))

    def tape(self, x):
        return super().tape(x, drive=31., mix=33.)

    def echo(self, x, times):
        name = "ValhallaDelay"
        options = dict(mode="HiFi", era="Present", delaystyle="Dual", mix=100.,
                       delaylsync="Msec", delayrsync="Msec", delayl_ms=times[0],
                       delayr_ms=times[1], feedback=0., width=100., age=0.,
                       moddepth=0., wow=0., flutter=0., ducking=0.)
        try:
            path = studio_plugins.ROOT/"ValhallaDSP"/"ValhallaDelay.vst3"
            if not path.is_file():
                raise FileNotFoundError("未安装")
            self.room = studio_plugins.load_insert(path)
            for k, v in options.items():
                setattr(self.room, k, v)
            return self.process(x, name, options, space=True)
        except Exception as err:
            self.fallback(name, err)
            return ensemble.Native().echo(x, times)
        finally:
            self.room = None

    def space(self, x, spec):
        # Explicitly discard the previous instance. reset=True alone is not
        # sufficient for all reverbs to erase another stem's diffusion tail.
        self.room = None
        try:
            result = super().space(x, spec)
            if self.room is not None:
                self.rooms.append(self.settings["ValhallaVintageVerb"])
            return result
        finally:
            self.room = None

    def plate(self, x, params):
        name = "ValhallaPlate"
        options = studio_plugins.settings(params)[name]
        try:
            self.room = studio_plugins.load_insert(studio_plugins.PATHS[name])
            for k, v in options.items():
                setattr(self.room, k, v)
            y = self.process(x, name, options, space=True)
            self.plates.append(self.settings[name])
            self.settings[name] = self.plates[0]
            return y
        except Exception as err:
            self.fallback(name, err)
            return ensemble.Native().plate(x, params)
        finally:
            self.room = None


def run(folder):
    def load(key):
        return np.load(folder/(key+".npy"), mmap_mode="r", allow_pickle=False)
    lead, band = load("direct"), load("band")
    bg = load("harmony") if (folder/"harmony.npy").is_file() else None
    spec, info = json.loads((folder/"params.json").read_text("utf8"))
    fx = Inserts()
    with np.load(folder/"controls.npz", allow_pickle=False) as f:
        out = ensemble._finish(lead, band, bg, dict(f), spec, info, fx)
    info["plugins"] += [name for name in fx.plugins if name not in info["plugins"]]
    info["fallbacks"].extend(fx.errors)
    info["plugin_settings"].update(fx.settings)
    info["ensemble"].update(early_instances=fx.rooms, plate_instances=fx.plates)
    for key, data in zip(("solo", "wet", "music", "bg"), out, strict=True):
        np.save(folder/(key+".npy"), data, allow_pickle=False)
    (folder/"result.json").write_text(json.dumps(info, ensure_ascii=False, allow_nan=False), "utf8")


if __name__ == "__main__":
    run(Path(sys.argv[1]))
