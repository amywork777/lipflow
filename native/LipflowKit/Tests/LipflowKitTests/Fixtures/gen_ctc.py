"""CTC prefix-score fixtures from the repo's own scorer (`espnet.nets.scorers.ctc.CTCPrefixScorer`
over `CTCPrefixScoreTH._call_fast`), on random log-probabilities.

Run from the repo root with the app's env:
    .venv/bin/python native/LipflowKit/Tests/LipflowKitTests/Fixtures/gen_ctc.py

Each case runs a few steps of a small beam: at every step the scorer gets the hypotheses' prefixes
and their pre-beam ids, and the fixture keeps the full (n_hyps, V) scores it returns; then some
(hypothesis, token) pairs are kept with `select_state` for the next step, as the beam search does.
The ids sometimes include the previous token (the repeated-label rule), eos and blank.
"""
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))

def f32(v):
    """The shortest decimal that reads back as the same float32 (halves the JSON size)."""
    return float(repr(np.float32(v)))

ROOT = os.path.abspath(os.path.join(HERE, "..", "..", "..", "..", ".."))
sys.path.insert(0, ROOT)

from espnet.nets.scorers.ctc import CTCPrefixScorer  # noqa: E402


class _LogSoftmax(torch.nn.Module):
    """Stands in for the model's CTC module: `log_softmax(x)` of x that already are log-probs."""

    def log_softmax(self, x):
        return torch.log_softmax(x, dim=-1)


def run_case(rng, T, V, steps, beam, snum):
    eos = V - 1
    logits = torch.tensor(rng.normal(0, 2.0, (T, V)), dtype=torch.float32)
    logp = torch.log_softmax(logits, -1)
    scorer = CTCPrefixScorer(_LogSoftmax(), eos)
    scorer.batch_init_state(logp)  # assumes batch 1; log_softmax of log-probs is the identity
    yseqs = [[eos]]  # [sos]
    states = [None]
    out_steps = []
    for step in range(steps):
        n = len(yseqs)
        ids = []
        for h in range(n):
            pool = list(rng.permutation(np.arange(1, V - 1)))  # neither blank nor eos
            chosen = pool[:snum]
            r = rng.random()
            if r < 0.3:
                chosen[0] = eos
            elif r < 0.4:
                chosen[0] = 0  # blank
            if step > 0 and rng.random() < 0.6 and yseqs[h][-1] not in chosen:
                chosen[rng.integers(snum)] = yseqs[h][-1]  # repeated label
            ids.append([int(c) for c in chosen])
        y = torch.tensor(yseqs, dtype=torch.int64)
        scores, st = scorer.batch_score_partial(y, torch.tensor(ids, dtype=torch.int64), states, logp)
        # keep `beam` (hyp, token) pairs among the scored, non-eos, non-blank ones
        cands = [(h, t) for h in range(n) for t in ids[h] if t not in (0, eos)]
        pick = [cands[i] for i in rng.choice(len(cands), size=min(beam, len(cands)), replace=False)]
        out_steps.append({
            "yseqs": yseqs, "ids": ids,
            "scores": [[f32(v) for v in row] for row in scores.tolist()],
            "select": [[int(h), int(t)] for h, t in pick],
        })
        states = [scorer.select_state(st, h, t) for h, t in pick]
        yseqs = [yseqs[h] + [t] for h, t in pick]
    used = scorer.impl.x[0, :, 0, :]  # the (T, V) log-probs the scorer actually used
    return {"frames": T, "vocab": V, "eos": eos, "blank": 0,
            "logp": [f32(v) for v in used.reshape(-1).tolist()], "steps": out_steps}


def main():
    rng = np.random.default_rng(7)
    cases = [run_case(rng, T=12, V=10, steps=5, beam=3, snum=4),
             run_case(rng, T=30, V=16, steps=8, beam=4, snum=6),
             run_case(rng, T=3, V=9, steps=2, beam=2, snum=6)]
    with open(os.path.join(HERE, "espnet_ctc_prefix.json"), "w") as f:
        json.dump({"cases": cases}, f)
    print("wrote", len(cases), "cases")


if __name__ == "__main__":
    main()
