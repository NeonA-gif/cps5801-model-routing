from pathlib import Path
import urllib.request, concurrent.futures, hashlib, json, time
ROOT=Path(__file__).resolve().parent
MODELS=[('0.5','9217f5db79a29953eb74d5343926648285ec7e67',491400032),('1.5','91cad51170dc346986eccefdc2dd33a9da36ead9',None)]
def run(size,rev,total):
 name=f'qwen2.5-{size}b-instruct-q4_k_m.gguf'
 url=f'https://huggingface.co/Qwen/Qwen2.5-{size}B-Instruct-GGUF/resolve/{rev}/{name}'
 if total is None:
  with urllib.request.urlopen(urllib.request.Request(url,headers={'Range':'bytes=0-0'}),timeout=60) as r:total=int(r.headers['Content-Range'].split('/')[-1])
 parts=ROOT/'models'/f'{size}_chunks';parts.mkdir(exist_ok=True)
 chunk_size=2*1024*1024
 def get(i):
  start=i*chunk_size;end=min(total,start+chunk_size)-1;p=parts/str(i)
  if p.exists() and p.stat().st_size==end-start+1:return
  for attempt in range(6):
   try:
    req=urllib.request.Request(url,headers={'Range':f'bytes={start}-{end}'})
    with urllib.request.urlopen(req,timeout=35) as r:
     assert r.status==206 and r.headers['Content-Range'].startswith(f'bytes {start}-'),str(r.headers)
     content=r.read();assert len(content)==end-start+1
    p.write_bytes(content)
    if i%25==0:print(size,'chunk',i,'of',(total+chunk_size-1)//chunk_size,flush=True)
    return
   except Exception as e:
    print(size,i,attempt,type(e).__name__,str(e)[:100],flush=True)
    if attempt==5:raise
 with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:list(ex.map(get,range((total+chunk_size-1)//chunk_size)))
 dest=ROOT/'models'/name;h=hashlib.sha256()
 with dest.open('wb') as out:
  for i in range((total+chunk_size-1)//chunk_size):
   b=(parts/str(i)).read_bytes();out.write(b);h.update(b)
 record={'file':name,'url':url,'bytes':total,'sha256':h.hexdigest()}
 (ROOT/'models'/f'{size}_manifest.json').write_text(json.dumps(record,indent=2));print(record,flush=True)
if __name__=='__main__':
 for item in MODELS:run(*item)
