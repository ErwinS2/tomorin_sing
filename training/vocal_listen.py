"""Local page and an allowlist of listening clips. Do not serve the project directory."""
import json
import re
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from urllib.parse import urlsplit

from assets import ROOT
from training.vocal_catalog import PAGE,_record

HOME=ROOT/"训练素材"/"发声分类"
PORT=17871


def bundle():
    data=json.loads((HOME/"分类结果.json").read_text("utf8"))
    paths={}
    items=[]
    for i,row in enumerate(data,1):
        item=_record(row,i,ROOT,HOME)
        p=(ROOT/row["listen"]).resolve(strict=True)
        if not re.fullmatch(r"[A-Z]\d{3}",row["id"]) or p.suffix.lower()!=".wav" or not p.is_relative_to(ROOT/"训练素材"):
            raise ValueError("目录或名称异常")
        key="/audio/"+row["id"]+".wav"
        if key in paths:raise ValueError("重复编号")
        item["listen"]=key
        paths[key]=p
        items.append(item)
    html=PAGE.replace("__RECORDS__",json.dumps(items,ensure_ascii=False,allow_nan=False).replace("<",r"\u003c"))
    return html.encode("utf8"),paths


class Player(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.headers.get("Host") not in {f"127.0.0.1:{PORT}",f"localhost:{PORT}"}:
            self.send_error(403)
            return
        route=urlsplit(self.path).path
        if route=="/":
            body,kind=self.server.html,"text/html; charset=utf-8"
        elif route in self.server.audio:
            body,kind=self.server.audio[route].read_bytes(),"audio/wav"
        else:
            self.send_error(404)
            return
        n=len(body)
        start,end=0,n-1
        partial=self.headers.get("Range")
        if partial:
            match=re.fullmatch(r"bytes=(\d{1,12})-(\d{0,12})",partial)
            if not match:
                self.send_error(416)
                return
            start=int(match[1])
            end=min(end,int(match[2] or end))
            if start>end:
                self.send_error(416)
                return
        self.send_response(206 if partial else 200)
        self.send_header("Content-Type",kind)
        self.send_header("Accept-Ranges","bytes")
        if partial:self.send_header("Content-Range",f"bytes {start}-{end}/{n}")
        self.send_header("Content-Length",str(end-start+1))
        self.send_header("Cache-Control","no-store")
        self.send_header("Referrer-Policy","no-referrer")
        self.send_header("Cross-Origin-Resource-Policy","same-origin")
        self.end_headers()
        if self.command!="HEAD":
            try:self.wfile.write(body[start:end+1])
            except (ConnectionError,OSError):pass

    do_HEAD=do_GET

    def log_message(self,*args):pass


if __name__=="__main__":
    with ThreadingHTTPServer(("127.0.0.1",PORT),Player) as srv:
        srv.html,srv.audio=bundle()
        print("http://127.0.0.1:%s/"%PORT,len(srv.audio),flush=True)
        srv.serve_forever()
