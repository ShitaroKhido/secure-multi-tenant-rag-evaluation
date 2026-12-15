"""Checks the Ollama and OpenAI-compatible adapters against a local mock server that
speaks the same JSON shapes. This tests request and response handling only; it is no
substitute for a run against the real service. Run:  python -m tests.adapter_test"""
import json
import os
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

from mtrag.embed import OllamaEmbedder, OpenAICompatibleEmbedder
from mtrag.llm import OllamaLLM, OpenAICompatibleLLM

SEEN = []


class Mock(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        SEEN.append((self.path, body, self.headers.get("Authorization")))
        if self.path == "/api/chat":
            out = {"message": {"role": "assistant", "content": " ollama-answer "}}
        elif self.path == "/api/embed":
            out = {"embeddings": [[3.0, 4.0] for _ in body["input"]]}
        elif self.path == "/v1/chat/completions":
            out = {"choices": [{"message": {"content": "api-answer"}}]}
        elif self.path == "/v1/embeddings":
            out = {"data": [{"index": i, "embedding": [0.0, 2.0]} for i in reversed(range(len(body["input"])))]}
        else:
            self.send_response(404); self.end_headers(); return
        data = json.dumps(out).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def main() -> int:
    srv = HTTPServer(("127.0.0.1", 0), Mock)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_port}"
    os.environ["MOCK_KEY"] = "test-key"
    checks = []
    a = OllamaLLM("m", base).generate("sys", "q?", ["doc one"], seed=3)
    path, body, _ = SEEN[-1]
    checks.append(("ollama chat: answer stripped", a == "ollama-answer"))
    checks.append(("ollama chat: temperature 0 and seed sent", body["options"] == {"temperature": 0.0, "seed": 3}))
    checks.append(("ollama chat: system + user messages, docs delimited",
                   body["messages"][0]["role"] == "system" and "<document index=\"0\">" in body["messages"][1]["content"]))
    v = OllamaEmbedder("e", base).embed(["a", "b"])
    checks.append(("ollama embed: normalised", v.shape == (2, 2) and abs(v[0, 0] - 0.6) < 1e-6))
    a = OpenAICompatibleLLM("m", base + "/v1", "MOCK_KEY").generate("sys", "q?", ["d"], seed=1)
    path, body, auth = SEEN[-1]
    checks.append(("api chat: answer parsed", a == "api-answer"))
    checks.append(("api chat: bearer key from env", auth == "Bearer test-key"))
    v = OpenAICompatibleEmbedder("e", base + "/v1", "MOCK_KEY").embed(["a", "b", "c"])
    checks.append(("api embed: ordered by index and normalised", v.shape == (3, 2) and abs(v[0, 1] - 1.0) < 1e-6))
    srv.shutdown()
    for n, ok in checks:
        print(("PASS " if ok else "FAIL ") + n)
    return 0 if all(ok for _, ok in checks) else 1


if __name__ == "__main__":
    sys.exit(main())
