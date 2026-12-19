"""Local blind listening room. Audio routes and responses carry no model names."""
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from http.client import HTTPConnection, HTTPException
from pathlib import Path
from urllib.parse import urlsplit
from shutil import copyfileobj
from itertools import permutations
import argparse
import hashlib
import json
import re
import secrets
import soundfile as sf

ROOT=Path(__file__).resolve().parents[1]
UI=ROOT/"studio"
BASE=ROOT/"训练记录"/"三版盲听12"
ALBUM=BASE/"试听"
PORT=17887
URL=f"http://127.0.0.1:{PORT}/"
NAMES={"E":"E 版 · 第 20 轮","G":"G 版 · 第 15 轮","E435":"E435 · GanbareShamiko"}
SPOTS={
    "搁浅":((62.2,"前段高音"),(207.9,"连续高音"),(217.14,"高音字头")),
    "普通朋友":((103.3,"持续高音"),(178.21,"短元音衔接"),(230.96,"轻声咬字")),
    "浪漫血液":((68.6,"前段高音"),(174.76,"高音起音"),(213.5,"字头与长音")),
    "黑色幽默":((28.12,"换气后弱音"),(116.36,"辅音力度"),(212.2,"强弱过渡")),
}


def ensure(ok):
    if not ok:
        raise ValueError("试听文件或本轮记录异常，请复核验收清单")


def revision(p):
    st=p.stat()
    return st.st_ino,st.st_size,st.st_mtime_ns


def validate():
    file=ALBUM/"验收.json"
    content=file.read_bytes()
    info=json.loads(content)
    songs,files,seen=[],{},set()
    ensure(set(info)=={f"{i}/{mode}" for i in range(4) for mode in ("dry","mix")})
    for i,(title,times) in enumerate(SPOTS.items()):
        ref=info[f"{i}/dry"]
        frames=ref["frames"]
        ensure(frames>44100*60 and all(5<t<frames/44100-5 for t,_ in times))
        songs.append(dict(title=title,seconds=frames/44100,highlights=[dict(at=t,label=s) for t,s in times]))
        for mode in ("dry","mix"):
            row=info[f"{i}/{mode}"]
            ensure(row["title"]==title and row["frames"]==frames and row["pitch"]==7 and row["kind"]==mode
                   and all(row[k]==ref[k] for k in ("source","guide","pitch_hash","band","seed","device"))
                   and set(row["versions"])==set(NAMES))
            levels=[]
            for a,m in row["versions"].items():
                ensure(m["file"]==f"{i}/{a}_{mode}.wav" and m["frames"]==frames
                       and m["model"]==ref["versions"][a]["model"] and m["index"]==ref["versions"][a]["index"]
                       and abs(m["output_lufs"]-row["target_lufs"])<=.005 and m["output_peak"]<=-1.1)
                p=ALBUM/m["file"]
                ensure(p.resolve().is_relative_to(ALBUM.resolve()) and p.is_file() and not p.is_symlink())
                stamp=revision(p)
                wave=sf.info(p)
                ensure(wave.samplerate==44100 and wave.frames==frames and wave.channels==2 and
                       wave.format=="WAV" and wave.subtype=="PCM_24" and stamp[1]==44+frames*6)
                with p.open("rb") as stream:
                    sha=hashlib.file_digest(stream,"sha256").hexdigest()
                ensure(sha==m["sha256"] and sha not in seen and revision(p)==stamp)
                seen.add(sha)
                levels.append(m["output_lufs"])
                files[i,mode,a]=(p,stamp)
            ensure(max(levels)-min(levels)<=.01 and len(set(m["model"] for m in row["versions"].values()))==3)
    return songs,files,hashlib.sha256(content).hexdigest()


def draw(rev):
    file=BASE/("轮次-"+rev[:16]+".json")
    if not file.exists():
        # Distinct permutations keep each letter from representing the same voice across the album.
        orders=secrets.SystemRandom().sample(list(permutations(NAMES)),4)
        with file.open("x",encoding="utf8") as stream:
            json.dump(dict(id=secrets.token_hex(16),rev=rev,orders=orders),stream)
    state=json.loads(file.read_bytes())
    ensure(state["rev"]==rev and len(state["orders"])==4 and
           all(len(o)==3 and set(o)==set(NAMES) for o in state["orders"]))
    return state["id"],[dict(zip("ABC",o)) for o in state["orders"]]


def player():
    songs,files,rev=validate()
    rid,keys=draw(rev)
    pages={"/":"tri12.html",**{"/"+s+".svg":s+".svg" for s in ("shore","friends","romance","nocturne")}}
    class Room(BaseHTTPRequestHandler):
        def allowed(self):
            host=self.headers.get("Host")
            return host in (f"127.0.0.1:{self.server.server_port}",f"localhost:{self.server.server_port}") and (
                not self.headers.get("Origin") or self.headers.get("Origin")=="http://"+host)

        def headers_for(self,mime,n):
            self.send_response(200)
            self.send_header("Content-Type",mime)
            self.send_header("Content-Length",str(n))
            self.send_header("Cache-Control","private, no-store")
            self.send_header("Cross-Origin-Resource-Policy","same-origin")
            self.send_header("Content-Security-Policy","default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; frame-ancestors 'none'; base-uri 'none'")
            self.send_header("X-Content-Type-Options","nosniff")
            self.end_headers()

        def send(self,data,mime="application/json; charset=utf-8"):
            if not isinstance(data,bytes):
                data=json.dumps(data,ensure_ascii=False).encode()
            self.headers_for(mime,len(data))
            if self.command!="HEAD":
                self.wfile.write(data)

        def do_GET(self):
            if not self.allowed():
                return self.send_error(403)
            route=urlsplit(self.path).path
            if route=="/api/session":
                return self.send(dict(id=rid,songs=songs))
            if route in pages:
                return self.send((UI/pages[route]).read_bytes(),
                                 "image/svg+xml" if route.endswith(".svg") else "text/html; charset=utf-8")
            match=re.fullmatch(r"/audio/([0-3])/(dry|mix)/([ABC])\.wav",route)
            if not match:
                return self.send_error(404)
            i,kind,slot=match.groups()
            p,stamp=files[int(i),kind,keys[int(i)][slot]]
            if not p.is_file() or p.is_symlink() or revision(p)!=stamp:
                return self.send_error(409)
            self.headers_for("audio/wav",stamp[1])
            if self.command!="HEAD":
                try:
                    with p.open("rb") as stream:
                        copyfileobj(stream,self.wfile,262144)
                except (ConnectionError,TimeoutError):
                    pass

        do_HEAD=do_GET

        def do_POST(self):
            if not self.allowed():
                return self.send_error(403)
            match=re.fullmatch(r"/api/reveal/([0-3])",self.path)
            if not match:
                return self.send_error(404)
            self.send(dict(labels={letter:NAMES[v] for letter,v in keys[int(match[1])].items()}))

        def log_message(self,*args):
            pass
    return Room


def running():
    conn=HTTPConnection("127.0.0.1",PORT,timeout=2)
    try:
        conn.request("GET","/")
        reply=conn.getresponse()
        return reply.status==200 and reply.read(512000)==(UI/"tri12.html").read_bytes()
    except (OSError,HTTPException):
        return False
    finally:
        conn.close()


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--open",action="store_true")
    parser.add_argument("--verify",action="store_true")
    options=parser.parse_args()
    if options.verify:
        songs,files,_=validate()
        print(len(songs),"songs,",len(files),"files verified")
        return
    if options.open:
        import webbrowser
        if running():
            webbrowser.open(URL)
            return
    with ThreadingHTTPServer(("127.0.0.1",PORT),player()) as http:
        print(URL,flush=True)
        if options.open:
            webbrowser.open(URL)
        http.serve_forever()


if __name__=="__main__":
    main()
