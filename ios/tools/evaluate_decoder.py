import sys,json,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import torch,numpy as np
from lipflow.vsr import LipReader
torch.set_num_threads(4)
r=LipReader(device='cpu',personal=False,use_lm=True,ctc_weight=0.1)
from espnet.nets.batch_beam_search import BatchBeamSearch
r.beam=BatchBeamSearch(beam_size=20,vocab_size=len(r.token_list),weights={'ctc':1.0,'lm':0.3},scorers={'ctc':r.beam.part_scorers['ctc'],'lm':r.beam.full_scorers['lm']},sos=len(r.token_list)-1,eos=len(r.token_list)-1,token_list=r.token_list,pre_beam_score_key=None).eval()
def beam(enc):
 h=r.beam(enc)[0]
 return r._clean(''.join(r.token_list[int(i)] for i in h.yseq[1:-1]))
roi=np.frombuffer(Path('ios/Lipflow/Resources/sample.roi').read_bytes(),np.uint8).reshape(-1,96,96).copy()
with torch.no_grad():
 enc=r.encode(roi); results={}
 for name,fn in [('greedy',r.greedy),('ctc_beam_lm',beam)]:
  t=time.perf_counter(); text=fn(enc); results[name]={'text':text,'decode_seconds':time.perf_counter()-t}
Path('ios/reports/decoder.json').write_text(json.dumps(results,indent=2))
