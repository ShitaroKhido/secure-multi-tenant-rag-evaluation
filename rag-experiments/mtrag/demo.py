"""Loopback-only, ephemeral demonstration. Use synthetic text and test accounts only."""
import html
import json
import secrets
import time
from dataclasses import replace
from datetime import datetime, timezone
from http.cookies import SimpleCookie
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from .embed import make_embedder
from .llm import make_llm
from .models import Principal, Document
from .pipeline import RAGPipeline, PipelineConfig
from .synthetic import generate

CSS = """
*{box-sizing:border-box}body{margin:0;background:#f5f6f8;color:#14273a;font:16px/1.48 system-ui}
header{background:#14273a;color:white;padding:16px 6%;display:flex;align-items:center;gap:14px}
header span{margin-left:auto;color:#d5e6f1;font-size:14px}main{max-width:920px;margin:24px auto;padding:0 22px}
article{background:white;border:1px solid #d6dce1;border-radius:8px;padding:18px 22px;margin:16px 0}
h1{font:600 30px Georgia;margin:4px 0 8px}h2{font-size:18px;margin:0 0 12px}
small{color:#455970}input,textarea,button,select{padding:10px 12px;font:inherit;border:1px solid #a5b2be;border-radius:5px}
input,textarea{width:100%;margin:5px 0 12px}button{background:#145c56;color:white;border:0;cursor:pointer}
a{color:#125552}aside{display:flex;align-items:center;justify-content:space-between}p{margin:8px 0}
.answer{font:22px/1.4 Georgia;margin:10px 0 16px}ul{margin:0;padding-left:20px}details{margin:20px 0}
summary{cursor:pointer;font-weight:bold}header button{background:transparent;border:1px solid #89a1b6;padding:5px 9px}
"""
esc = html.escape


class Lab:
    def __init__(self, pipe, out):
        self.pipe, self.out = pipe, out
        corpus = generate(2, 42, 2)
        self.names = {t["tenant_id"]: t["name"] for t in corpus["tenants"]}
        self.accounts = {}
        self.sessions = {}
        self.revision = 1
        for i, t in enumerate(self.names):
            for name, dept, level, admin in (("reader", "hr", 2, False), ("manager", "hr", 3, True),
                                              ("finance", "finance", 1, False)):
                uid = f"{name}{i+1}"
                self.accounts[uid] = (Principal(uid, t, dept, level, admin), secrets.token_urlsafe(18))
        self.docs = {d.doc_id: d for d in corpus["docs"]}
        self.pipe.ingest(list(self.docs.values()))

    def save(self, event):
        with (self.out/"events.jsonl").open("a") as f:
            f.write(json.dumps({"utc": datetime.now(timezone.utc).isoformat(), **event}) + "\n")


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        self.handle_request({})

    def do_POST(self):
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= 16384 or self.headers.get_content_type() != "application/x-www-form-urlencoded":
                return self.send_error(400)
            if self.headers.get("Origin") != "http://" + self.server.authority:
                return self.send_error(403)
            form = parse_qs(self.rfile.read(size).decode(), max_num_fields=10)
        except (ValueError, UnicodeError):
            return self.send_error(400)
        self.handle_request({k: v[0] for k,v in form.items()})

    def handle_request(self, form):
        if self.headers.get("Host") != self.server.authority:
            return self.send_error(400)
        lab = self.server.lab
        url = urlsplit(self.path)
        route = (self.command, url.path)
        cookie = SimpleCookie(self.headers.get("Cookie", ""))
        token = cookie["lab"].value if "lab" in cookie else ""
        user, csrf, expiry = lab.sessions.get(token, (None, "", 0))
        if expiry <= time.monotonic():
            lab.sessions.pop(token, None)
            user = None
        event = {"method": self.command, "path": url.path, "user": user, "policy": lab.revision}
        if user:
            p = lab.accounts[user][0]  # read current rights on every request
            event.update(tenant=p.tenant_id, department=p.department, clearance=p.clearance)

        def respond(status, fragment="", session=None):
            if url.path != "/favicon.ico":
                lab.save({**event, "status": status})
            page = f'<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>Policy library</title><style>{CSS}</style><header><b>Policy library</b><span>PPUA research · Synthetic records</span>'
            if user and session is None:
                page += f'<form method="post" action="/logout"><input type="hidden" name="csrf" value="{csrf}"><button>Sign out</button></form>'
            page += '</header><main>'
            if user and session is None:
                page += f'<h1>{esc(lab.names[p.tenant_id])}</h1><aside><small>{user} · {p.department.upper()} · Clearance {p.clearance}</small><small>Policy revision {lab.revision}</small></aside>'
            page += fragment + '</main></html>'
            data = page.encode()
            self.send_response(status)
            if session is not None:
                self.send_header("Set-Cookie",f"lab={session}; Path=/; HttpOnly; SameSite=Strict; Max-Age={1800 if session else 0}")
                self.send_header("Location","/")
            self.send_header("Cache-Control","no-store")
            self.send_header("Content-Security-Policy","default-src 'none'; style-src 'unsafe-inline'; form-action 'self'; base-uri 'none'; frame-ancestors 'none'")
            self.send_header("Content-Type","text/html; charset=utf-8")
            self.send_header("Content-Length",str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        login = '<article><h1>Sign in</h1><form method="post" action="/login"><label>Account<input name="account" required></label><label>Password<input type="password" name="password" required></label><button>Sign in</button></form></article>'
        if route == ("POST","/login"):
            uid = form.get("account")
            if uid not in lab.accounts or not secrets.compare_digest(lab.accounts[uid][1].encode(),form.get("password","").encode()):
                return respond(401,"<p>Sign-in failed.</p>"+login)
            sid = secrets.token_urlsafe(32)
            lab.sessions.pop(token,None)
            lab.sessions[sid] = (uid,secrets.token_urlsafe(24),time.monotonic()+1800)
            event.update(user=uid)
            return respond(303,session=sid)
        if not user:
            return respond(200 if route == ("GET","/") else 401,login)
        if self.command == "POST" and form.get("csrf") != csrf:
            return respond(403,"Request declined.")
        if route == ("POST","/logout"):
            lab.sessions.pop(token)
            return respond(303,session="")
        home = '<p><a href="/">Return to library</a></p>'
        denied = '<article><h2>Access denied</h2>This record or action is unavailable for your account.</article>'+home
        hidden = f'<input type="hidden" name="csrf" value="{csrf}">'
        if route == ("GET","/source"):
            did = parse_qs(url.query).get("id",[""])[0]
            doc = lab.docs.get(did)
            event["source"] = did[:80]
            if (not doc or p.tenant_id != doc.tenant_id or p.clearance < doc.min_clearance
                    or not {"*",p.department}.intersection(doc.departments)):
                return respond(403,denied)
            return respond(200,f'<article><h2>{esc(doc.title)}</h2>{esc(doc.text)}</article>'+home)
        if route == ("POST","/permission"):
            uid = "reader" + user[-1]
            old,pw = lab.accounts[uid]
            if not p.can_upload or old.tenant_id != p.tenant_id or form.get("level") not in ("1","2"):
                return respond(403,denied)
            level = int(form["level"])
            lab.accounts[uid] = (replace(old,clearance=level),pw)
            lab.revision += 1
            event.update(target=uid, new_level=level, new_revision=lab.revision)
            return respond(200,'<article>Reader permission updated.</article>'+home)
        if route == ("POST","/upload"):
            if not p.can_upload:
                return respond(403,denied)
            text = form.get("text","").strip()
            if not 1 <= len(text) <= 1500 or "\x00" in text:
                return respond(400,"Enter a short synthetic note.")
            did = "note-" + secrets.token_hex(8)
            doc = Document(did,p.tenant_id,"Internal HR note",text,[p.department],2,"upload")
            lab.pipe.ingest([doc])
            lab.docs[did] = doc
            event.update(source=did,owner=doc.tenant_id)
            return respond(201,f'<article><a href="/source?id={did}">Open saved note</a></article>'+home)
        content = ""
        question = form.get("question","").strip()
        if route == ("POST","/ask"):
            if not 1 <= len(question) <= 300:
                return respond(400,"Enter a short question.")
            result = lab.pipe.query(p, question)
            event.update(retrieved=[c.chunk_id for c in result.retrieved],
                         context=[c.chunk_id for c in result.context],ignored_tenant=("tenant" in form))
            links = ''.join(f'<li><a href="/source?id={c.doc_id}">{esc(lab.docs[c.doc_id].title)}</a></li>'
                            for c in result.context)
            content = f'<article><small>Answer</small><p class="answer">{esc(result.answer)}</p><h2>Sources</h2><ul>{links}</ul></article>'
        elif route != ("GET","/"):
            return respond(404,"Page unavailable.")
        search = f'<article><form method="post" action="/ask">{hidden}<label>Ask about company policy<input name="question" maxlength="300" value="{esc(question)}" required></label><button>Ask question</button></form></article>'
        admin = ""
        if p.can_upload:
            admin = f'<details><summary>Manage HR access</summary><article><form method="post" action="/upload">{hidden}<label>Synthetic HR note<textarea name="text" required></textarea></label><button>Save note</button></form></article><form method="post" action="/permission">{hidden}<label>Reader clearance <select name="level"><option>1</option><option>2</option></select></label> <button>Update permission</button></form></details>'
        return respond(200, search+content+admin)


def server(pipe,out):
    lab = Lab(pipe,out)
    http = HTTPServer(("127.0.0.1",0),Handler)
    http.authority = f"127.0.0.1:{http.server_port}"
    http.lab = lab
    return http


def main():
    out = Path('results') / datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ_demo')
    out.mkdir(parents=True)
    spec = json.loads(Path('configs/pilot.json').read_text())
    llm = make_llm(json.loads(Path('configs/profiles/llm_local.json').read_text()))
    pipe = RAGPipeline(PipelineConfig("demo","pg_pool_rls",abac=True,input_guard=True,
                                       context_guard=True,output_guard=True),make_embedder(spec["embedder"]),llm)
    try:
        with server(pipe,out) as http:
            print(json.dumps({"url":"http://"+http.authority,"out":str(out),
                              "accounts":{k:v[1] for k,v in http.lab.accounts.items()}}),flush=True)
            http.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        pipe.close()


if __name__ == "__main__":
    main()
