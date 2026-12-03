"""Real-clip PyTorch/Core ML parity; report WER separately from conversion agreement."""
import json, sys, time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import numpy as np
import torch
import coremltools as ct
from convert import load
from lipflow.face import FaceTracker, mouth_rois
from lipflow.offline import load_clip
from lipflow.vsr import LipReader

def edit(a,b):
    row=list(range(len(b)+1))
    for i,x in enumerate(a):
        nxt=[i+1]
        for j,y in enumerate(b): nxt.append(min(nxt[-1]+1,row[j+1]+1,row[j]+(x!=y)))
        row=nxt
    return row[-1]

def text(ids,tokens):
    prev=-1; out=[]
    for i in ids:
        if i!=prev and i: out.append(tokens[i])
        prev=i
    return LipReader._clean(''.join(out))

if __name__=='__main__':
    torch.set_num_threads(4)
    reader, pt=load()
    ml=ct.models.MLModel('ios/Lipflow/Resources/VisualCTC.mlpackage',compute_units=ct.ComputeUnit.CPU_ONLY)
    cases=[('2016-03-12',20.420,28.094,'BORN IN NEW YORK CITY AND RAISED MOSTLY IN CHICAGO NANCY DAVIS GRADUATED FROM SMITH COLLEGE IN NINETEEN FORTY THREE'),
           ('2017-01-07',11.111,20.387,'SINCE THE DAYS OF GEORGE WASHINGTON PRESIDENTS HAVE DELIVERED SOME FORM OF FINAL MESSAGE WHILE IN OFFICE A FAREWELL ADDRESS TO THE AMERICAN PEOPLE')]
    results=[]
    for name,start,end,truth in cases:
        tracker=FaceTracker(); ts,frames,anchors=load_clip(f'samples/{name}.mov',tracker,start,end); tracker.close()
        idx=reader.resample(ts,len(ts)); roi=mouth_rois([frames[i] for i in idx],[anchors[i] for i in idx])
        x=reader.to_tensor(roi).unsqueeze(0)
        with torch.no_grad(): a=pt(x).numpy()
        before=time.perf_counter(); b=ml.predict({'video':x.numpy()})['logits']; elapsed=time.perf_counter()-before
        ai=a.argmax(-1).flatten(); bi=b.argmax(-1).flatten(); at=text(ai,reader.token_list); bt=text(bi,reader.token_list)
        results.append(dict(clip=name,start=start,end=end,frames=len(roi),truth=truth,pytorch=at,coreml=bt,frame_token_agreement=float((ai==bi).mean()),pytorch_wer=edit(truth.split(),at.split())/len(truth.split()),coreml_wer=edit(truth.split(),bt.split())/len(truth.split()),logits_max_abs=float(np.max(np.abs(a-b))),mac_cpu_seconds=elapsed))
        if len(results)==1:
            Path('ios/Lipflow/Resources/sample.roi').write_bytes(roi.tobytes())
            Path('ios/Lipflow/Resources/sample.json').write_text(json.dumps({'frames':len(roi),'text':bt}))
    report={'model_bytes':sum(p.stat().st_size for p in Path('ios/Lipflow/Resources/VisualCTC.mlpackage').rglob('*') if p.is_file()),'compute':'Mac CPU only; not iPhone timing','cases':results}
    Path('ios/reports/parity.json').write_text(json.dumps(report,indent=2)); print(json.dumps(report,indent=2))
    assert all(r['frame_token_agreement']>=0.95 for r in results), 'Quantization token agreement below 95% gate'
