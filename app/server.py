"""Stdlib HTTP server so v1 runs anywhere with zero installs.
Production swap: FastAPI + Postgres/pgvector behind the same /ask contract.
Run: python3 -m app.server  -> http://localhost:8000"""
import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from .copilot import Copilot

bot = Copilot()
PAGE = """<!doctype html><meta charset=utf-8><title>NordWerk Copilot (fictional)</title>
<h1>NordWerk support copilot — fictional demo</h1>
<label>Role <select id=r><option>employee<option>manager<option>hr<option>finance<option>admin</select></label>
<input id=q size=60 placeholder="Ask in English, Arabic or French">
<button onclick="ask()">Ask</button><pre id=o></pre>
<script>async function ask(){let res=await fetch('/ask',{method:'POST',headers:{'Content-Type':'application/json'},
body:JSON.stringify({query:q.value,role:r.value})});o.textContent=JSON.stringify(await res.json(),null,2)}</script>"""

class H(BaseHTTPRequestHandler):
    def do_GET(self):
        body = PAGE.encode()
        self.send_response(200); self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)
    def do_POST(self):
        if self.path != "/ask":
            self.send_response(404); self.end_headers(); return
        data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        body = json.dumps(bot.ask(data.get("query", ""), data.get("role", "employee")),
                          ensure_ascii=False).encode()
        self.send_response(200); self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)
    def log_message(self, *a): pass

if __name__ == "__main__":
    print("http://localhost:8000")
    HTTPServer(("127.0.0.1", 8000), H).serve_forever()
