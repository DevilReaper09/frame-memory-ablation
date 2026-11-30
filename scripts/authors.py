"""Read exact pinned author sources supplied separately; execute selected original routines only."""
import ast,base64,hashlib,sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import four_selectors as s
FS_PIN='ac846a9a4aec841e483b1dc5d620dfe426bde853'
TSN_PIN='2f0468e049760530b4995bf72c8a512623929c39'
DATA='dda1583743528403aa97a4bde8c0305deacfb5a618c9c61937703e59ae76d27a'
BUFFER='3ca6953b972184a71a6d01ec6f73c305a53a3b38c3592141411b2e5133f84512'
TSN='5d451a5340c8dd2c36557b0cfcddaa488f869c452dadc9cf93cec459842c5d63'
def sha(b):return hashlib.sha256(b).hexdigest()
def configure(fs_dir,tsn_path,aks_path,stdin_bundle,ports):
 if ports:
  assert not stdin_bundle and tsn_path is None and aks_path is None
  return (lambda rgb,vs,K:s.select(rgb,vs,K,s.configured_aks)),dict(mode='parity-ports-index-only')
 if stdin_bundle:
  import json
  assert tsn_path is None and aks_path is None
  r=json.load(sys.stdin);tb=base64.b64decode(r['tsn'],validate=True);ab=base64.b64decode(r['aks'],validate=True)
 else:
  assert tsn_path and aks_path,'provide --tsn-dataset and --aks-source or --author-sources-stdin'
  tb=Path(tsn_path).read_bytes();ab=Path(aks_path).read_bytes()
 f=Path(fs_dir);dp=(f/'data_utils.py').read_bytes();bp=(f/'mem_buffer.py').read_bytes()
 assert (sha(dp),sha(bp),sha(tb),sha(ab))==(DATA,BUFFER,TSN,s.AKS_SHA),'Released selector source hashes do not match.'
 da,ba,ta=map(ast.parse,(dp,bp,tb))
 ev=next(x for x in da.body if isinstance(x,ast.FunctionDef) and x.name=='even_sampling_indices')
 clas=next(x for x in ba.body if isinstance(x,ast.ClassDef) and x.name=='MemoryBuffer')
 fs=next(x for x in clas.body if isinstance(x,ast.FunctionDef) and x.name=='get_frame_sampling_indices')
 tn=next(x for x in ast.walk(ta) if isinstance(x,ast.FunctionDef) and x.name=='_get_test_indices')
 g={'np':np}
 exec(compile(ast.Module(body=[ev,fs,tn],type_ignores=[]),'hash-pinned authors FrameSamp/TSN AST','exec'),g)
 aks,desc=s.load_official(ab)
 def pick(rgb,vs,K):
  H=len(rgb);assert H>K in (8,16) and len(vs)==H
  out=dict(FrameSamp=tuple(g[fs.name](SimpleNamespace(num_views=1),H-1,K*16,16)),
           TSN=tuple(int(t)-1 for t in g[tn.name](SimpleNamespace(new_length=1,num_segments=K),SimpleNamespace(num_frames=H))),
           Custom_anchored_motion=s.motion(rgb,K),AKS_CLIP=aks(vs,K))
  assert all(len(x)==len(set(x))==K and tuple(sorted(x))==x and 0<=x[0]<x[-1]<H for x in out.values())
  return out
 return pick,dict(mode='authors-exact',FrameSamp=dict(repo_commit=FS_PIN,source_sha256=[DATA,BUFFER]),
                  TSN=dict(repo_commit=TSN_PIN,source_sha256=TSN),
                  AKS=dict(repo_commit=s.AKS_PIN,source_sha256=s.AKS_SHA),custom='ours')
