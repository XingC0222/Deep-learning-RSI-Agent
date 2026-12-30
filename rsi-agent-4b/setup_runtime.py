"""Windows x64. Bootstrap the pinned model and inference server with SHA checks."""
import argparse
import shutil
import urllib.request
import zipfile
import os
import subprocess
from pathlib import Path
from local_llm import DEFAULT_HOME,GGUF,MODEL_SHA,ZIP,ZIP_SHA,EXE_SHA,check

UPSTREAM = "unsloth/Qwen3-4B-Instruct-2507-GGUF/resolve/"
MODELS = [
    "https://modelscope.cn/models/"+UPSTREAM+"master/"+GGUF,
    "https://huggingface.co/"+UPSTREAM+"a06e946bb6b655725eafa393f4a9745d460374c9/"+GGUF]
BINS = ["https://github.com/ggml-org/llama.cpp/releases/download/b13721/"+ZIP]


def obtain(dest,sha,urls,local):
    if dest.exists():
        check(dest,sha)
        return
    if local:
        origin = local/dest.name
        check(origin,sha)
        try:
            os.link(origin,dest)
        except OSError:
            shutil.copyfile(origin,dest)
        check(dest,sha)
        return
    tmp=dest.with_suffix(dest.suffix+".part")
    for url in urls:
        try:
            print("Downloading",url,flush=True)
            req=urllib.request.Request(url,headers={"User-Agent":"RSI-4B/1"})
            with urllib.request.urlopen(req,timeout=90) as r, tmp.open("wb") as f:
                i=0
                while True:
                    data=r.read(4*1024*1024)
                    if not data:
                        break
                    f.write(data)
                    i+=1
                    if not i%32:
                        print(i*4,"MiB",flush=True)
            check(tmp,sha)
            tmp.rename(dest)
            return
        except (OSError,RuntimeError) as e:
            print(type(e).__name__,str(e)[:150])
    raise RuntimeError("Could not fetch a verified copy of "+dest.name)


def main(home,local):
    home.mkdir(parents=True,exist_ok=True)
    obtain(home/ZIP,ZIP_SHA,BINS,local)
    obtain(home/GGUF,MODEL_SHA,MODELS,local)
    with zipfile.ZipFile(home/ZIP) as z:
        z.extractall(home/"vulkan")
    exe=home/"vulkan"/"llama-server.exe"
    check(exe,EXE_SHA)
    print("Model and backend verified. Devices:",flush=True)
    subprocess.run([str(exe.resolve()),"--list-devices"],check=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--home",type=Path,default=DEFAULT_HOME)
    p.add_argument("--from-dir",type=Path)
    args=p.parse_args()
    main(args.home,args.from_dir)
