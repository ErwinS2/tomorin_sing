"""Rubber Band Library 4.0.0, R3 two-pass offline pitch shifting, no other engine."""
import ctypes as c
from pathlib import Path
import numpy as np
from assets import ROOT, digest

DLL = ROOT / "models/backing/rubberband-4.0.0/rubberband.dll"
DLL_SHA = "8e800f4cb7b8798cd7ae1da135900ee391261ac56fe41324aeb87a2a322bb557"
ARCHIVE_SHA = "af050313ee63bc18b35b2e064e5dce05b276aaf6d1aa2b8a82ced1fe2f8028e9"
SR, BLOCK, PAD = 44100, 4096, 16384
Ptr = c.POINTER(c.c_float)


def _bind():
    if not DLL.is_file() or digest(DLL) != DLL_SHA:
        raise RuntimeError("本机 Rubber Band R3 组件缺失或版本不匹配")
    library = c.CDLL(str(DLL))
    def api(name, out, *args):
        method = getattr(library, "rubberband_"+name)
        method.restype = out
        method.argtypes = args
        return method
    state, u, d = c.c_void_p, c.c_uint, c.c_double
    return dict(new=api("new",state,u,u,c.c_int,d,d),free=api("delete",None,state),
                version=api("get_engine_version",c.c_int,state), pitch=api("get_pitch_scale",d,state),
                length=api("set_expected_input_duration",None,state,u),
                block=api("set_max_process_size",None,state,u),
                study=api("study",None,state,c.POINTER(Ptr),u,c.c_int),
                process=api("process",None,state,c.POINTER(Ptr),u,c.c_int),
                available=api("available",c.c_int,state),
                retrieve=api("retrieve",u,state,c.POINTER(Ptr),u))


def _channels(matrix, offset):
    return (Ptr * 2)(*(row[offset:].ctypes.data_as(Ptr) for row in matrix))


def transpose(x, steps, *, preserve=False, report=None):
    if (x.dtype != np.float32 or x.ndim!=2 or x.shape[1]!=2 or not np.isfinite(x).all()
            or not -12 <= steps <= 12):
        raise ValueError("需要 44.1 kHz float32 双声道，移调不超过八度")
    if not steps or not np.any(x):
        return x.copy()
    r = _bind()
    ratio = 2.**(steps/12.)
    flags = 0x20000000 | 0x10000000 | (0x01000000 if preserve else 0)
    h = r["new"](SR,2,flags,1.,ratio)
    if not h:
        raise RuntimeError("Rubber Band 初始化失败")
    try:
        if r["version"](h)!=3 or abs(r["pitch"](h)-ratio) > 1.e-9:
            raise RuntimeError("未使用 R3 或移调参数错误")
        src = np.ascontiguousarray(np.pad(x.T,((0,0),(PAD,PAD)),mode="reflect"))
        n = src.shape[1]
        dst = np.empty((2,n+BLOCK),dtype="f")
        r["length"](h,n)
        r["block"](h,BLOCK)
        at = 0
        for phase in ("study","process"):
            for start in range(0,n,BLOCK):
                size=min(n-start,BLOCK)
                r[phase](h,_channels(src,start),size,int(start+size==n))
                if phase=="study":
                    continue
                while (got:=r["available"](h))>0:
                    take=min(BLOCK,got)
                    if at+take>dst.shape[1] or r["retrieve"](h,_channels(dst,at),take)!=take:
                        raise RuntimeError("离线读回异常")
                    at+=take
        if at!=n or r["available"](h)!=-1:
            raise RuntimeError(f"R3 时长或末端异常 {at}/{n}")
        if report is not None:
            report.update(engine="Rubber Band 4.0.0",engine_version=3,options=hex(flags),sample_rate=SR,
                          multiresolution=True,channels_together=True,preserve_formants=preserve,
                          time_scale=1.,pitch_scale=ratio,frames=len(x),padding=PAD,passes=["study","process"],
                          binary_sha256=digest(DLL),archive_sha256=ARCHIVE_SHA)
        out=dst[:,PAD:PAD+len(x)].T.copy()
        if not np.any(out) or not np.isfinite(out).all():
            raise RuntimeError("R3 输出异常")
        return out
    finally:
        r["free"](h)
