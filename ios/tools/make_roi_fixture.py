"""Regenerate cross-language ROI test data from the unchanged desktop implementation."""
import json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from lipflow.face import mouth_rois, STABLE_REFERENCE
frames=[np.random.default_rng(i).integers(0,256,(256,256),dtype=np.uint8) for i in range(9)]
anchors=[STABLE_REFERENCE.astype(np.float32)+np.array([i*.3,i*.7],np.float32) for i in range(9)]
anchors[0]=anchors[4]=anchors[-1]=None
out=ROOT/'ios/LipflowTests'
(out/'roi-fixture.json').write_text(json.dumps({'anchors':[a.flatten().tolist() if a is not None else [] for a in anchors]}))
(out/'gray.bin').write_bytes(np.stack(frames).tobytes())
(out/'expected.bin').write_bytes(mouth_rois(frames,anchors).tobytes())
(ROOT/'ios/Lipflow/Resources/reference.json').write_text(json.dumps(STABLE_REFERENCE.flatten().tolist()))
