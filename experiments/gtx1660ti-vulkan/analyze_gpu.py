"""Fit on calibration only; frozen gates evaluated once on the held-out pilot."""
import sys,json,time,hashlib,platform,re,datetime
from pathlib import Path
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'vendor'))
import numpy as np,sklearn,scipy
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold,cross_val_predict
from sklearn.metrics import roc_auc_score,brier_score_loss
from scipy.stats import spearmanr
SEED=5801
SUBJECTS=['abstract_algebra','high_school_computer_science','logical_fallacies','professional_law','college_physics','high_school_world_history']
def log_event(record):
 with (ROOT/'runs/gpu_analysis_runs.jsonl').open('a') as f:f.write(json.dumps({'date':datetime.datetime.now().astimezone().isoformat(),'seed':SEED,**record})+'\n')
def load(size):
 rows=[json.loads(l) for l in (ROOT/'runs'/f'E0{5 if size=="0.5" else 6}_{size}b.jsonl').read_text(encoding='utf-8').splitlines()]
 for r in rows:
  r['strict_answer']=r['answer'];r['strict_correct']=r['correct']
  # Version 2 accepts an unambiguous leading choice letter as well as Answer:.
  match=re.search(r'Answer\s*:\s*([ABCD])\b',r['raw_output'],re.I) or re.match(r'^\s*([ABCD])(?=[.\):\s]|$)',r['raw_output'])
  ambiguous=bool(match and re.match(r'\s*(?:and|or|,|&|/|\+)\s*[ABCD]\b',r['raw_output'][match.end():],re.I))
  r['answer']=match[1].upper() if match and not ambiguous else None
  r['correct']=r['answer']==r['gold']
  r['parser_version']='v2-leading-option-fallback'
 (ROOT/'runs'/f'parsed_gpu_{size}b.json').write_text(json.dumps(rows,indent=2),encoding='utf-8')
 return rows
def features(r):
 q=r['question'];opts=np.array([len(x) for x in r['choices']],float)
 return [r['confidence'] if r['confidence'] is not None else 0,int(r['confidence'] is None),len(q),sum(c.isdigit() for c in q)/max(len(q),1),float(opts.std()/max(opts.mean(),1)),r['tokens_predicted']]+[int(r['subject']==s) for s in SUBJECTS]
def rule(r):
 f=features(r)
 return int(f[2]>400)+int(f[3]>.05)+int(f[4]>1)+int(r['answer'] is None)
def tie(r):return int(hashlib.sha256(r['id'].encode()).hexdigest()[:12],16)/16**12*1e-8
def ece(y,p):
 return sum(abs(float(y[(p>=lo)&(p<hi)].mean())-float(p[(p>=lo)&(p<hi)].mean()))*int(((p>=lo)&(p<hi)).sum())/len(y) for lo,hi in zip(np.arange(10)/10,np.arange(1,11)/10+np.array([0]*9+[1e-8])) if ((p>=lo)&(p<hi)).any())
def calibration(rows):
 valid=[r for r in rows if r['confidence'] is not None]
 if not valid:return {'n':0,'missing':len(rows),'ece10':None,'brier':None,'failure_auroc':None,'spearman':None,'confidence_values':{}}
 y=np.array([r['correct'] for r in valid],int);p=np.array([r['confidence'] for r in valid])
 return {'n':len(valid),'missing':len(rows)-len(valid),'ece10':ece(y,p),'brier':float(brier_score_loss(y,p)),'failure_auroc':float(roc_auc_score(1-y,1-p)) if len(set(y))>1 else None,'spearman':float(spearmanr(p,y).statistic) if np.std(p)>0 else None,'confidence_values':dict(zip(*[a.tolist() for a in np.unique(p,return_counts=True)]))}
def main():
 small,large=load('0.5'),load('1.5');assert len(small)==len(large)==120
 byid={r['id']:r for r in large};large=[byid[r['id']] for r in small]
 ci=np.array([i for i,r in enumerate(small) if r['split']=='calibration']);ti=np.array([i for i,r in enumerate(small) if r['split']=='test'])
 X=np.array([features(r) for r in small]);y=np.array([not r['correct'] for r in small],int)
 cv=StratifiedKFold(n_splits=5,shuffle=True,random_state=SEED)
 learners={'G-LR':make_pipeline(StandardScaler(),LogisticRegression(C=1,max_iter=1000,random_state=SEED)), 'G-RF':RandomForestClassifier(n_estimators=100,max_depth=3,min_samples_leaf=5,random_state=SEED,n_jobs=1)}
 scores={'G-Rule':np.array([rule(r) for r in small],float),'G-Verb':np.array([1-r['confidence'] if r['confidence'] is not None else 1 for r in small])}
 oof={};fit_seconds={}
 import pickle
 for name,clf in learners.items():
  t=time.perf_counter();oof[name]=cross_val_predict(clf,X[ci],y[ci],cv=cv,method='predict_proba')[:,1]
  clf.fit(X[ci],y[ci]);scores[name]=clf.predict_proba(X)[:,1];fit_seconds[name]=time.perf_counter()-t
  log_event({'run_id':'E03' if name=='G-LR' else 'E04','model':name,'calibration_n':len(ci),'folds':5,'fit_and_cv_seconds':fit_seconds[name],'parameters':{k:str(v) for k,v in clf.get_params().items()}})
  (ROOT/'runs'/f'gpu_{name}.pkl').write_bytes(pickle.dumps(clf))
 t=time.perf_counter()
 for _ in range(100):learners['G-LR'].predict_proba(X[ti])
 lr_ms=(time.perf_counter()-t)/100/len(ti)*1000
 a=np.array([r['correct'] for r in small])[ti];b=np.array([r['correct'] for r in large])[ti]
 cost0=np.array([(r['tokens_evaluated']+r['tokens_predicted'])*.5 for r in small])[ti]
 cost1=np.array([(r['tokens_evaluated']+r['tokens_predicted'])*1.5 for r in large])[ti]
 t0=np.array([r['elapsed_s'] for r in small])[ti];t1=np.array([r['elapsed_s'] for r in large])[ti]
 rng=np.random.default_rng(SEED);boots=rng.integers(0,len(ti),(10000,len(ti)))
 result={'models':{},'routing':[],'thresholds':{},'fit_seconds':fit_seconds,'lr_predict_ms_per_item_batch60':lr_ms,'calibration_labels':{'wrong':int(y[ci].sum()),'correct':int((1-y[ci]).sum())},'versions':{'python':platform.python_version(),'numpy':np.__version__,'sklearn':sklearn.__version__,'scipy':scipy.__version__}}
 for size,rows in [('0.5',small),('1.5',large)]:
  test=[rows[i] for i in ti]
  result['models'][size]={'calibration':calibration(test),'accuracy':float(np.mean([r['correct'] for r in test])),'correct':sum(r['correct'] for r in test),'strict_correct':sum(r['strict_correct'] for r in test),'strict_invalid_answers':sum(r['strict_answer'] is None for r in test),'invalid_answers':sum(r['answer'] is None for r in test),'median_latency_s':float(np.median([r['elapsed_s'] for r in test])),'total_prompt_tokens':sum(r['tokens_evaluated'] for r in rows),'total_output_tokens':sum(r['tokens_predicted'] for r in rows),'generation_cap_hits_test':sum(r['tokens_predicted']>=48 for r in test),'generation_cap_hits_all':sum(r['tokens_predicted']>=48 for r in rows)}
 masks={};rowsout=[]
 for name,score in scores.items():
  cs=oof.get(name,score[ci]);cs=cs+np.array([tie(small[i]) for i in ci])
  threshold=float(np.quantile(cs,.7));mask=(score[ti]+np.array([tie(small[i]) for i in ti]))>threshold
  masks[name]=mask;result['thresholds'][name]=threshold
 def summary(name,mask,always=None):
  if always=='small':z=a;cost=cost0;lat=t0
  elif always=='large':z=b;cost=cost1;lat=t1
  else:z=np.where(mask,b,a);cost=cost0+mask*cost1;lat=t0+mask*t1
  ci95=np.quantile(z[boots].mean(axis=1),[.025,.975]);delta=(z.astype(float)-a)[boots].mean(axis=1)
  return {'method':name,'accuracy':float(z.mean()),'correct':int(z.sum()),'accuracy_ci95':ci95.tolist(),'delta_small_ci95':np.quantile(delta,[.025,.975]).tolist(),'escalations':int(mask.sum()),'escalation_rate':float(mask.mean()),'token_parameter_proxy_relative_always_1.5':float(cost.sum()/cost1.sum()),'replay_mean_service_s':float(lat.mean()),'rescues':int((mask&~a&b).sum()) if always is None else None,'regressions':int((mask&a&~b).sum()) if always is None else None,'unnecessary_escalations':int((mask&a).sum()) if always is None else None,'missed_small_errors':int((~mask&~a).sum()) if always is None else None}
 result['routing']=[summary('Always 0.5B',np.zeros(60,bool),'small'),summary('Always 1.5B',np.ones(60,bool),'large')]+[summary(n,m) for n,m in masks.items()]
 oracle=(~a)&b;result['routing'].append(summary('Hindsight rescue oracle',oracle))
 k=int(masks['G-LR'].sum());random_acc=[];random_cost=[]
 for _ in range(1000):
  m=np.zeros(60,bool);m[rng.choice(60,k,replace=False)]=True
  random_acc.append(np.where(m,b,a).mean());random_cost.append((cost0+m*cost1).sum()/cost1.sum())
 result['random_matched_lr']={'draws':1000,'seed':SEED,'escalations':k,'mean_accuracy':float(np.mean(random_acc)),'sd_accuracy':float(np.std(random_acc)),'mean_proxy_relative_always_1.5':float(np.mean(random_cost))}
 result['pairwise']={'both_correct':int((a&b).sum()),'rescues_available':int((~a&b).sum()),'regressions_available':int((a&~b).sum()),'both_wrong':int((~a&~b).sum())}
 for j,i in enumerate(ti):rowsout.append({'id':small[i]['id'],'small_correct':bool(a[j]),'large_correct':bool(b[j]),'gates':{n:bool(m[j]) for n,m in masks.items()}})
 (ROOT/'runs/gpu_gate_decisions.json').write_text(json.dumps(rowsout,indent=2))
 (ROOT/'runs/gpu_metrics.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
 log_event({'run_id':'E05','event':'held_out_evaluation_complete','test_n':len(ti),'bootstrap_resamples':10000,'random_masks':1000,'parser_version':'v2-leading-option-fallback','metrics_file':'gpu_metrics.json'})
if __name__=='__main__':main()
