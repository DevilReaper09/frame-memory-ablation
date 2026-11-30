"""Only four S20 selectors: exact indexed schedules, sealed archive input parity."""
import hashlib,heapq,io,json,posixpath
from pathlib import Path
from types import SimpleNamespace
import numpy as np
AKS_SHA='594557130aa702fb1c3eafae9df120514d36e9684443b415e0483dce14b4f149'
AKS_PIN='b0b8a58fedf1d05d78151e2969cecde60e83721d'
def framesamp(H,K):
 return tuple(map(int,np.linspace(0,H-1,K,dtype=np.int32)))
def tsn(H,K):
 # Deterministic released test-view single-RGB branch; one-based offsets translated to zero-based.
 assert H>K
 tick=(H-1+1)/float(K)
 return tuple(int(tick/2.0+tick*i) for i in range(K))
def motion_mass(rgb):
 gray=rgb.astype(np.float32).mean(-1);gray[:,:12]=0
 m=np.zeros(len(rgb));m[1:]=np.abs(np.diff(gray,axis=0)).mean((1,2))
 return (m>np.median(m)).astype(float)+1e-6
def motion(rgb,K):
 H=len(rgb);w=motion_mass(rgb)
 t=np.arange(1,H-1);c=np.cumsum(w[t],dtype=float)
 a=t[np.searchsorted(c,(np.arange(K-2)+.5)*c[-1]/(K-2))]
 keep=[0,H-1];free=list(map(int,t))
 for pivot in a:
  i=min(free,key=lambda j:(abs(j-int(pivot)),j));free.remove(i);keep.append(i)
 return tuple(sorted(keep))
def configured_aks(scores,K):
 """Local parity port: configured depth cap with released floor allocation, no quota repair."""
 x=np.array(scores,dtype=np.float64)
 span=np.ptp(x);assert K in (8,16) and len(x)>=K and np.isfinite(x).all() and span>1e-8
 x=(x-x.min())/span
 queue=[(0,len(x),0)]; keep=[]
 while queue:
  l,r,dep=queue.pop(0);leaf=x[l:r]
  u=heapq.nlargest(K,range(len(leaf)),leaf.__getitem__)
  stop=np.mean(leaf[u])-np.mean(leaf)>.8 and np.std(leaf)>-100
  if stop or dep=={8:3,16:4}[K]:
   keep += [l+j for j in heapq.nlargest(int(K/2**dep),range(len(leaf)),leaf.__getitem__)]
  else:
   split=l+(r-l)//2;assert l<split<r
   queue.extend(((l,split,dep+1),(split,r,dep+1)))
 assert len(set(keep))==len(keep)==K
 return tuple(sorted(keep))
def load_official(path):
 """Optional execute unchanged upstream main; no third-party code shipped or gathered."""
 if path is None:return configured_aks,'selector parity port (pinned official parity via index gates)'
 source=path if isinstance(path,bytes) else Path(path).read_bytes();assert hashlib.sha256(source).hexdigest()==AKS_SHA
 s={'__name__':'_pinned_official_AKS'};exec(compile(source,'official AKS frame_select.py','exec'),s)
 class Buffer(io.StringIO):
  def __exit__(self,*args):
   self.output=self.getvalue();return super().__exit__(*args)
 def pick(scores,K):
  o=Buffer()
  target='/virtual/RoboMME/clip/selected_frames.json'
  files={('scores','r'):lambda:io.StringIO(json.dumps([list(map(float,scores))])),
         ('frames','r'):lambda:io.StringIO(json.dumps([list(range(len(scores)))])),(target,'w'):lambda:o}
  s['open']=lambda fn,m='r':files[fn,m]()
  s['os']=SimpleNamespace(path=SimpleNamespace(join=posixpath.join,exists=lambda p:p in ('/virtual/RoboMME','/virtual/RoboMME/clip')))
  s['main'](SimpleNamespace(score_path='scores',frame_path='frames',output_file='/virtual',dataset_name='RoboMME',
         extract_feature_model='clip',max_num_frames=K,ratio=1,t1=.8,t2=-100,all_depth={8:3,16:4}[K]))
  return tuple(json.loads(o.output)[0])
 return pick,'unchanged released source main '+AKS_PIN
def select(rgb,vs,K,aks):
 H=len(rgb);assert K in (8,16) and len(vs)==H
 ix={'FrameSamp':framesamp(H,K),'TSN':tsn(H,K),'Custom_anchored_motion':motion(rgb,K),'AKS_CLIP':aks(vs,K)}
 assert all(len(set(v))==len(v)==K and list(v)==sorted(v) and 0<=v[0]<=v[-1]<H for v in ix.values())
 return ix
