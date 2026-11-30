"""Signed S20 inputs, strict source decoder, timing views and nonleaking folds."""
from pathlib import Path
from collections import Counter
import gzip,hashlib,json
P=Path(__file__).resolve().parent
INPUT=P/'inputs'
TASKS=('VideoUnmaskSwap','ButtonUnmaskSwap')
METHODS=('FrameSamp','TSN','Custom_anchored_motion','AKS_CLIP')
KS=(8,16)
SPLIT='test_s20'
CONDS=('orig','e00',*[f'e{i:02d}' for i in range(1,10)],'e20')
def rs(f):
 with gzip.open(f,'rt') as u:yield from map(json.loads,u)
def jr(f):return json.loads(Path(f).read_text())
def sha(b):return hashlib.sha256(b).hexdigest()
def filehash(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def load_inputs(directory=INPUT):
 directory=Path(directory)
 c=jr(directory/'CHECKSUMS.json')
 assert c['split']==SPLIT and c['no_historical_choices_exported']
 checked={'inputs/'+z for z in ('roster.jsonl.gz','main_index_gates.jsonl.gz','timing_index_gates.jsonl.gz','aks_relevance.jsonl.gz','timing_views.json')}|{'reader.py','detectors.py'}
 assert set(c['files'])==checked and all(filehash(directory/Path(k).name if k.startswith('inputs/') else P/k)==v for k,v in c['files'].items())
 def make(rows,index,keep=lambda r:r):
  out={}
  for r in rows:
   k=index(r);assert k not in out and not {'learned_choice','hand_choice','learned_correct','hand_correct'}&r.keys()
   out[k]=keep(r)
  return out
 ck=lambda r:(r['task'],r['seed'])
 ro=make(rs(directory/'roster.jsonl.gz'),ck)
 e={k:r for k,r in ro.items() if r['status']=='included'}
 assert len(ro)==1200 and Counter(r['status'] for r in ro.values())=={'included':1154,'logged generator failure':16,'target beyond three pixels':30}
 assert Counter(k[0] for k in e)=={TASKS[0]:595,TASKS[1]:559}
 assert Counter(k[0] for k,r in e.items() if r['k16_common'])=={TASKS[0]:362,TASKS[1]:559}
 A=make(rs(directory/'main_index_gates.jsonl.gz'),lambda r:(ck(r),r['K'],r['method']),lambda r:tuple(r['indices']))
 B=make(rs(directory/'timing_index_gates.jsonl.gz'),lambda r:(r['seed'],r['condition'],r['K'],r['method']),lambda r:tuple(r['indices']))
 AK=make(rs(directory/'aks_relevance.jsonl.gz'),ck)
 timing=make((r for r in jr(directory/'timing_views.json') if r['status']['status']=='included'),lambda r:r['seed'])
 assert (len(A),len(B),len(timing),len(AK))==(9232,28704,299,1154)
 assert set(A)=={(k,K,m) for k in e for K in KS for m in METHODS}
 assert set(B)=={(s,c,K,m) for s in timing for c in CONDS for K in KS for m in METHODS}
 assert set(AK)==set(e) and all((TASKS[0],s) in e for s in timing)
 return ro,e,A,B,AK,timing
