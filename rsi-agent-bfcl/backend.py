"""A local, 8192-context inference process using the existing pinned 4B artifacts."""
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import secrets
import socket
import subprocess
import time
import urllib.request
from benchmark import ROOT,save,sha

MODEL='Qwen3-4B-Instruct-2507-Q4_K_M.gguf'
MODEL_SHA='3605803b982cb64aead44f6c1b2ae36e3acdb41d8e46c8a94c6533bc4c67e597'
EXE_SHA='fd312169d2c8e477bfee1ee09a9ded4f925e2caee513e1d9bdbd0e94dcaca48e'
DEFAULT_HOME=ROOT.parent/'rsi-agent-4b/.runtime'

def filehash(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for block in iter(lambda:f.read(4<<20),b''):h.update(block)
    return h.hexdigest()

def gpu():
    try:return subprocess.check_output(['nvidia-smi','--query-gpu=name,memory.used,memory.total,utilization.gpu',
                                      '--format=csv,noheader'],timeout=8).decode().strip()
    except (OSError,subprocess.SubprocessError):return None

class Client:
    def __init__(self,port,key,out):
        self.port,self.key,self.count,self.out=port,key,0,Path(out)
        self.http=urllib.request.build_opener(urllib.request.ProxyHandler({}))
        self.log=(self.out/'responses.jsonl').open('x',encoding='utf8')
    def request(self,path,data=None,timeout=120):
        req=urllib.request.Request(f'http://127.0.0.1:{self.port}'+path,
            headers={'Authorization':'Bearer '+self.key,'Content-Type':'application/json'},
            data=None if data is None else json.dumps(data).encode())
        with self.http.open(req,timeout=timeout) as r:return json.load(r)
    def complete(self,messages,schema,tag,max_tokens=220):
        prompt=''.join('<|im_start|>'+m['role']+'\n'+m['content']+'<|im_end|>\n' for m in messages)
        prompt+='<|im_start|>assistant\n'
        payload={'prompt':prompt,'n_predict':max_tokens,'temperature':0,'seed':17,'json_schema':schema,
                 'cache_prompt':True,'stream':False,'stop':['<|im_end|>']}
        start=time.perf_counter()
        result=self.request('/completion',payload)
        self.count+=1
        response={'raw':result['content'],'seconds':round(time.perf_counter()-start,5),
                  'predicted':result.get('tokens_predicted'),'evaluated':result.get('tokens_evaluated'),
                  'truncated':result.get('truncated',False),'stopped_limit':result.get('stopped_limit'),
                  'timings':result.get('timings',{})}
        print(json.dumps({'index':self.count,'tag':tag,'request':payload,'response':response},ensure_ascii=False),
              file=self.log,flush=True)
        if response['truncated']:raise RuntimeError('Context truncated; inspect '+str(self.out))
        return response

@contextmanager
def server(out,home=DEFAULT_HOME,context=8192):
    home,out=Path(home).resolve(),Path(out).resolve()
    out.mkdir(parents=True,exist_ok=True)
    model,exe=home/MODEL,home/'vulkan/llama-server.exe'
    assert filehash(model)==MODEL_SHA and filehash(exe)==EXE_SHA
    with socket.socket() as s:s.bind(('127.0.0.1',0));port=s.getsockname()[1]
    key=secrets.token_hex(24)
    cmd=[str(exe),'-m',str(model),'--host','127.0.0.1','--port',str(port),'-np','1',
         '-c',str(context),'-ngl','99','--device','Vulkan0','--no-webui','--cache-ram','0']
    info={'model':MODEL,'model_sha256':MODEL_SHA,'server_sha256':EXE_SHA,'context':context,
          'gpu_before':gpu(),'temperature':0,'inference_seed':17}
    client=Client(port,key,out)
    with (out/'server.log').open('wb') as f:
        proc=subprocess.Popen(cmd+['--api-key',key],cwd=exe.parent,stdout=f,stderr=subprocess.STDOUT,
              creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        try:
            for _ in range(250):
                if proc.poll() is not None:raise RuntimeError('Server failed; see '+str(out/'server.log'))
                try:
                    if client.request('/health',timeout=2).get('status')=='ok':break
                except OSError:pass
                time.sleep(.5)
            else:raise RuntimeError('Model load timeout')
            info['gpu_loaded']=gpu()
            print('Loaded',info['gpu_loaded'],flush=True)
            yield client
        finally:
            proc.terminate()
            try:proc.wait(10)
            except subprocess.TimeoutExpired:proc.kill();proc.wait()
            client.log.close()
            info['calls']=client.count
            save(out/'runtime.json',info)
