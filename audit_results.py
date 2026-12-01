"""Audit consistency of the result bank, derived gates and reported counts."""
import json,hashlib,math,zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parent
def main():
 selected=json.loads((ROOT/'data/selected_mmlu.json').read_text(encoding='utf-8'))
 assert len(selected)==120
 cal={r['question'] for r in selected if r['split']=='calibration'}
 test={r['question'] for r in selected if r['split']=='test'}
 assert not cal&test
 expected={r['id'] for r in selected};raw=[];parsed=[]
 for size,num in [('0.5',1),('1.5',2)]:
  r=[json.loads(x) for x in (ROOT/f'runs/E0{num}_{size}b.jsonl').read_text(encoding='utf-8').splitlines()]
  assert len(r)==120 and {x['id'] for x in r}==expected
  assert all(x['tokens_evaluated']>0 and x['tokens_predicted']>0 for x in r)
  assert not any(x['truncated'] for x in r)
  raw.append({x['id']:x for x in r})
  parsed.append({x['id']:x for x in json.loads((ROOT/f'runs/parsed_v2_{size}b.json').read_text(encoding='utf-8'))})
 assert all(raw[0][i]['prompt_sha256']==raw[1][i]['prompt_sha256'] for i in expected)
 decisions=json.loads((ROOT/'runs/gate_decisions.json').read_text());assert len(decisions)==60
 m=json.loads((ROOT/'runs/metrics.json').read_text())
 for row in m['routing']:
  name=row['method']
  if name.startswith('G-'):
   assert sum(d['gates'][name] for d in decisions)==row['escalations']
   correct=sum(parsed[1 if d['gates'][name] else 0][d['id']]['correct'] for d in decisions)
   assert correct==row['correct'] and math.isclose(correct/60,row['accuracy'])
   assert row['correct']==19+row['rescues']-row['regressions']
 assert [m['models'][s]['correct'] for s in ['0.5','1.5']]==[19,31]
 assert m['models']['0.5']['calibration']['n']==0
 assert m['models']['1.5']['calibration']['n']==45
 report={'status':'passed','raw_generations':240,'calibration_questions':60,'test_questions':60,'checks':['disjoint questions','identical prompts across models','positive token counts','no context truncation','all four gate counts and accuracy match decisions','rescue/regression identity','confidence denominators'],'generation_cap_hits':{s:sum(x['tokens_predicted']>=48 for x in raw[j].values()) for j,s in enumerate(['0.5','1.5'])}}
 (ROOT/'runs/audit.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
if __name__=='__main__':main()
