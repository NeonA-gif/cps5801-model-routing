from pathlib import Path
import sys,urllib.request,hashlib,json,random,concurrent.futures
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'vendor'))
import pyarrow.parquet as pq
REV='c30699e8356da336a370243923dbaf21066bb9fe'
SUBJECTS=['abstract_algebra','high_school_computer_science','logical_fallacies','professional_law','college_physics','high_school_world_history']
CAL_QUESTIONS=set()
def fetch(item):
 subject,split=item
 url=f'https://huggingface.co/datasets/cais/mmlu/resolve/{REV}/{subject}/{split}-00000-of-00001.parquet'
 p=ROOT/'data'/f'{subject}_{split}.parquet'
 if not p.exists():
  with urllib.request.urlopen(url,timeout=60) as r:p.write_bytes(r.read())
 rows=pq.read_table(p).to_pylist();rng=random.Random(5801)
 # Computer-science validation has only nine items; take one extra law item.
 count=9 if subject=='high_school_computer_science' and split=='validation' else 11 if subject=='professional_law' and split=='validation' else 10
 eligible=[i for i,r in enumerate(rows) if split!='test' or r['question'] not in CAL_QUESTIONS]
 ids=rng.sample(eligible,count)
 result=[]
 for idx in ids:
  r=rows[idx];result.append({'id':f'{subject}/{split}/{idx}','subject':subject,'split':'calibration' if split=='validation' else 'test','question':r['question'],'choices':r['choices'],'gold':'ABCD'[r['answer']]})
 return result,{'file':p.name,'url':url,'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'rows':len(rows),'selected_indices':ids}
if __name__=='__main__':
 with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:results=list(ex.map(fetch,[(s,'validation') for s in SUBJECTS]))
 CAL_QUESTIONS.update(r['question'] for rows,m in results for r in rows)
 with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:results+=list(ex.map(fetch,[(s,'test') for s in SUBJECTS]))
 data=[r for rows,m in results for r in rows]
 assert len(data)==120 and len(set(r['id'] for r in data))==120
 cal={r['question'] for r in data if r['split']=='calibration'}
 test={r['question'] for r in data if r['split']=='test'}
 assert not cal&test,'question overlap'
 (ROOT/'data/selected_mmlu.json').write_text(json.dumps(data,indent=2),encoding='utf-8')
 (ROOT/'data/mmlu_manifest.json').write_text(json.dumps([m for r,m in results],indent=2))
 print('MMLU: 60 calibration + 60 test; disjoint question texts; six subjects; calibration allocation 10/9/10/11/10/10; test 10 each.')
 for split in ['train','test']:
  p=ROOT/'data'/f'gsm8k_{split}.jsonl';rows=[json.loads(x) for x in p.read_text(encoding='utf-8').splitlines()]
  assert all('####' in r['answer'] for r in rows)
  print('GSM8K',split,len(rows),'answer markers validated; inference pending')
