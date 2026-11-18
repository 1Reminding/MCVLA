"""本地假网关：模拟 /chat/completions，用于在不花钱、不需要 key 的情况下端到端测试 judge_api.py + report.py。

返回的标签是根据条目 id 的哈希「随机」给的，只用来检验流程，不代表任何结果。
用法：python scripts/audit/mock_gateway.py --port 18999 [--fail-rate 0.1]
"""
import argparse
import hashlib
import json
import random
from http.server import BaseHTTPRequestHandler, HTTPServer

LABELS = ["PROGRESS", "NO_CHANGE", "REGRESS"]


def make_handler(fail_rate: float):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            n = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(n))
            if random.random() < fail_rate:
                self.send_response(503)
                self.end_headers()
                return
            text = json.dumps(body["messages"][-1]["content"][0]["text"])[:400] + body["model"]
            lab = LABELS[int(hashlib.md5(text.encode()).hexdigest(), 16) % 3]
            out = {"choices": [{"message": {"content": json.dumps({"label": lab, "confidence": 3, "reason": "mock"})}}]}
            data = json.dumps(out).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    return H


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=18999)
    ap.add_argument("--fail-rate", type=float, default=0.0)
    a = ap.parse_args()
    HTTPServer(("127.0.0.1", a.port), make_handler(a.fail_rate)).serve_forever()
