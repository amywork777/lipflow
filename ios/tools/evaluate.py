"""Reproducible smoke ablation; never label bundled samples held-out."""
import json,time, pathlib, os
import numpy as np
import coremltools as ct
root=pathlib.Path(os.environ.get('EVAL_ASSETS',str(pathlib.Path(__file__).resolve().parents[3]/'lipflow-ios')))
out=pathlib.Path(os.environ.get('EVAL_OUTPUT', str(pathlib.Path(__file__).resolve().parents[1]/'reports/evaluation.json')))
p=pathlib.Path(os.environ.get('EVAL_MODEL',str(root/'ios/Lipflow/Resources/VisualCTC.mlpackage')))
roi=np.frombuffer((root/'ios/Lipflow/Resources/sample.roi').read_bytes(),np.uint8).reshape(-1,96,96)
tokens=json.loads((root/'ios/Lipflow/Resources/tokens.json').read_text())
results=[]
for unit in [ct.ComputeUnit.CPU_ONLY,ct.ComputeUnit.CPU_AND_NE]:
 try:
  m=ct.models.MLModel(str(p),compute_units=unit)
  for fps in ([25] if os.environ.get('EVAL_BASELINE_ONLY') else [25,20,15]):
   for offset in ([4] if os.environ.get('EVAL_BASELINE_ONLY') else [0,4,8]):
    r=roi[np.arange(0,len(roi),25/fps).astype(int),offset:offset+88,offset:offset+88]
    x=((r.astype(np.float32)/255-.421)/.165)[None,None]
    m.predict({'video':x}); times=[]
    for _ in range(3):
     t=time.perf_counter(); y=m.predict({'video':x})['logits']; times.append(time.perf_counter()-t)
    ids=y.argmax(-1).flatten(); prev=-1; pieces=[]
    for i in ids:
     if i and i!=prev: pieces.append(tokens[i])
     prev=i
    results.append(dict(compute=unit.name,fps=fps,crop_offset=offset,seconds=times,text=''.join(pieces).replace('▁',' ').strip()))
    out.write_text(json.dumps(results,indent=2))
 except Exception as e:
  results.append(dict(compute=unit.name,error=str(e))); out.write_text(json.dumps(results,indent=2))
print(out)
