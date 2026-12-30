"""Pinned artifacts. The local inference worker is only alive during a run."""
from pathlib import Path
import hashlib
import json
import secrets
import socket
import subprocess
import time
import urllib.request
import urllib.error
from contextlib import contextmanager

ROOT = Path(__file__).resolve().parent
DEFAULT_HOME = ROOT / ".runtime"
GGUF = "Qwen3-4B-Instruct-2507-Q4_K_M.gguf"
MODEL_SHA = "3605803b982cb64aead44f6c1b2ae36e3acdb41d8e46c8a94c6533bc4c67e597"
ZIP = "llama-b13721-bin-win-vulkan-x64.zip"
ZIP_SHA = "3f70ff3e095674ff18579206c09eaf1a19f662b59fdea535fca6d7a589bdc2f5"
EXE_SHA = "fd312169d2c8e477bfee1ee09a9ded4f925e2caee513e1d9bdbd0e94dcaca48e"
GRAMMAR = r'''root ::= "login" | "read" | "approve" | "inventory" | "resize " [0-9] [0-9]? [0-9]? | "cancel" | "done" | "keep"'''


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(4 << 20), b""):
            h.update(block)
    return h.hexdigest()


def check(path, sha):
    if digest(path) != sha:
        raise RuntimeError("SHA-256 mismatch: " + str(path))


def gpu():
    cmd = ["nvidia-smi","--query-gpu=name,driver_version,memory.used,memory.total,utilization.gpu",
           "--format=csv,noheader"]
    try:
        return subprocess.check_output(cmd,timeout=8).decode().strip()
    except (OSError, subprocess.SubprocessError):
        return None


class Client:
    def __init__(self, port, key):
        self.key = key
        self.addr = "http://127.0.0.1:%d" % port
        self.local = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        self.count = 0
        self.elapsed = 0.0

    def request(self, path, data=None, timeout=90):
        req = urllib.request.Request(self.addr+path, headers={"Content-Type":"application/json",
                                     "Authorization":"Bearer "+self.key},
                                     data=None if data is None else json.dumps(data).encode())
        with self.local.open(req, timeout=timeout) as resp:
            return json.load(resp)

    def decide(self, prompt):
        start = time.perf_counter()
        result = self.request("/completion", {
            "prompt":prompt, "n_predict":12, "temperature":0.0, "seed":17, "grammar":GRAMMAR,
            "cache_prompt":True, "stream":False, "stop":["\n", "<|im_end|>"]})
        if result.get("truncated"):
            raise RuntimeError("Prompt exceeds context")
        sec = time.perf_counter() - start
        self.count += 1
        self.elapsed += sec
        return {"raw":result["content"],"seconds":round(sec,5),
                "predicted":result.get("tokens_predicted"),"evaluated":result.get("tokens_evaluated"),
                "timings":result.get("timings",{})}


@contextmanager
def server(home, out, device):
    home, out = Path(home).resolve(), Path(out).resolve()
    model, exe = home/GGUF, home/"vulkan"/"llama-server.exe"
    check(exe, EXE_SHA)
    check(model, MODEL_SHA)
    with socket.socket() as s:
        s.bind(("127.0.0.1",0))
        port = s.getsockname()[1]
    cmd = [str(exe),"-m",str(model),"--host","127.0.0.1","--port",str(port),"-np","1",
           "-c","2048","-ngl","99","--device",device,"--no-webui","--cache-ram","0"]
    info = {"model":GGUF,"model_sha256":MODEL_SHA,"server_sha256":EXE_SHA,
            "args":cmd[7:],"gpu_before":gpu(),"device":device}
    client = Client(port, secrets.token_hex(24))
    cmd += ["--api-key", client.key]
    logfile = out/"server.log"
    with logfile.open("wb") as f:
        sub = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, cwd=str(exe.parent),
                               creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
        try:
            deadline = time.monotonic()+155
            while time.monotonic()<deadline:
                if sub.poll() is not None:
                    raise RuntimeError("llama-server exited; see "+str(logfile))
                try:
                    if client.request("/health",timeout=2).get("status")=="ok":
                        break
                except (OSError,urllib.error.URLError):
                    pass
                time.sleep(.35)
            else:
                raise RuntimeError("Startup timeout")
            info["gpu_loaded"] = gpu()
            print("Loaded",info["gpu_loaded"],flush=True)
            yield client
        finally:
            sub.terminate()
            try:
                sub.wait(10)
            except subprocess.TimeoutExpired:
                sub.kill()
                sub.wait()
            info.update(calls=client.count,inference_seconds=round(client.elapsed,4))
            (out/"runtime.json").write_text(json.dumps(info,indent=2),encoding="utf-8")
