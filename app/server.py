"""Local-only model server. Model and routes stay in memory across requests."""
import argparse
import json
import os
import secrets
import statistics
import sys
import time
import traceback
import webbrowser
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Lock
from importlib.util import find_spec

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "experiment"
sys.path.insert(0, str(SRC))
from live import make_case

INFERENCE = Lock()
SECRET = secrets.token_hex(24)
KEYS = ["direct_25", "direct_12_5", "direct_6"]


def default_path():
    cfg=ROOT/"model-dir.txt"
    saved=os.environ.get("GPT2_DIR") or (cfg.read_text(encoding="utf-8-sig").strip() if cfg.exists() else "")
    if saved:
        return Path(saved.strip('"')).expanduser().resolve()
    fallback=ROOT/"models"/"gpt2_small_oasr_base_weights.pt"
    return fallback if fallback.is_file() else ROOT/"models"/"gpt2"

def is_pt(path):
    return path.is_file() and path.suffix.lower()==".pt"

class Engine:
    def __init__(self, path):
        import torch
        from fullname_backend import FullnameBackend
        from evaluate_new_names import load_masks, verify_tokenization, load_cases
        from routes import edge_order
        self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
        torch.backends.cuda.matmul.allow_tf32 = False
        self.backend = FullnameBackend(path, self.device, SRC/"tokenizer")
        if self.backend.edge_keys != tuple(edge_order()):
            raise ValueError("Edge order mismatch")
        verify_tokenization(self.backend.tokenizer, load_cases()[1])
        self.masks = load_masks(self.backend)
        self.key = None

    def predict(self, request):
        import torch
        from compare import two_steps
        from export_pruned_gpt2 import make_checkpoint, PrunedGPT2
        from oasr_qkv_ab import enable_batched_qkv
        key = request["key"]
        if key not in KEYS or request["giver"] not in [0, 1]:
            raise ValueError("invalid request")
        prompt, answer = make_case(request["a"], request["b"], request["giver"], request["place"])
        b = self.backend
        tok, model = b.tokenizer, b.model
        ids = tok.encode(prompt, add_special_tokens=False)
        gold = tok.encode(answer, add_special_tokens=False)
        if len(ids)!=17 or len(gold)!=2:
            raise ValueError("输入需要 17 个 token，答案需要 2 个 token")
        x = torch.tensor([ids], device=self.device)
        gpu = self.device.startswith("cuda")
        if self.key != key:
            _, mask = self.masks[key]
            gates = b._pack_runtime_masks(mask)
            compact = enable_batched_qkv(PrunedGPT2(make_checkpoint(model,b.edge_keys,mask,key)).eval())
            self.gates, self.compact, self.key = gates, compact, key

        def forward(t, gates=None):
            h = model(t, runtime_masks=gates, return_residual=True)
            return model.unembed(model.ln_final(h[:, -1])).float()

        out = []
        with torch.no_grad():
            for fn in [forward, lambda t: forward(t, self.gates), self.compact]:
                two_steps(fn,x)
                if gpu:
                    torch.cuda.synchronize()
                    base = torch.cuda.memory_allocated()
                    torch.cuda.reset_peak_memory_stats()
                times = []
                for _ in range(3):
                    start = time.perf_counter()
                    pred = two_steps(fn, x)
                    if gpu:
                        torch.cuda.synchronize()
                    times.append((time.perf_counter()-start)*1000)
                peak = (torch.cuda.max_memory_allocated()-base)/2**20 if gpu else None
                p = pred[0].tolist()
                out.append(dict(text=tok.decode(p), ids=p, correct=p==gold,
                                ms=round(statistics.median(times),2),extra=peak))
        return dict(prompt=prompt,answer=answer,results=out,
                    device=torch.cuda.get_device_name(0) if gpu else "CPU")


class Handler(BaseHTTPRequestHandler):
    def reply(self, status, data):
        html = isinstance(data, bytes)
        body = data if html else json.dumps(data).encode()
        self.send_response(status)
        self.send_header("Content-Type", ("text/html" if html else "application/json")+"; charset=utf-8")
        self.send_header("Cache-Control","no-store")
        self.send_header("Content-Length",str(len(body)))
        self.send_header("X-Frame-Options","DENY")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.headers.get("Host") != self.server.host or self.path not in ["/","/status"]:
            return self.reply(404,{})
        if self.path=="/status":
            path=self.server.path
            if not is_pt(path) and (not (path/"config.json").is_file() or not any((path/name).is_file() for name in ("model.safetensors","pytorch_model.bin","model.safetensors.index.json"))):
                return self.reply(200,dict(ready=False,message="未找到本地权重。请运行 choose_model.bat 选择本地权重，再重启服务。"))
            missing=[k for k in ["torch","numpy","transformers","transformer_lens","datasets"] if find_spec(k) is None]
            if missing:
                return self.reply(200,dict(ready=False,message="请先运行 setup.bat 补齐依赖并重启。缺少 "+", ".join(missing)))
            return self.reply(200,dict(ready=True,message="已找到权重文件和主要依赖。首次生成时加载模型，后续请求复用。"))
        page = (ROOT/"demo/index.html").read_bytes()
        self.reply(200,page.replace(b"__LOCAL_KEY__",SECRET.encode()))

    def do_POST(self):
        if (self.headers.get("Host") != self.server.host or self.path != "/predict"
                or self.headers.get("X-GC") != SECRET):
            return self.reply(403,{})
        with INFERENCE:
            self.infer_request()

    def infer_request(self):
        try:
            size = int(self.headers.get("Content-Length",0))
            if not 0 < size <= 2048:
                raise ValueError("请求长度异常")
            payload = json.loads(self.rfile.read(size))
            if self.server.engine is None:
                if not is_pt(self.server.path) and not (self.server.path/"config.json").is_file():
                    raise ValueError("请设置 GPT2_DIR 或放置 models/gpt2/config.json 和模型权重，然后重启。")
                self.server.engine = Engine(self.server.path)
            data = self.server.engine.predict(payload)
        except Exception as exc:
            traceback.print_exc()
            return self.reply(400,dict(error=str(exc)[:350]))
        self.reply(200,data)


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--model",type=Path,default=default_path())
    parser.add_argument("--port",type=int,default=8765)
    parser.add_argument("--no-browser",action="store_true")
    args=parser.parse_args()
    with ThreadingHTTPServer(("127.0.0.1",args.port),Handler) as srv:
        srv.host=f"127.0.0.1:{srv.server_port}"
        srv.path=args.model.resolve()
        srv.engine=None
        url="http://"+srv.host+"/"
        print(url,"| Ctrl+C to stop",flush=True)
        if not args.no_browser:
            webbrowser.open(url)
        try:
            srv.serve_forever()
        except KeyboardInterrupt:
            pass
