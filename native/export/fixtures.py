"""Write small JSON fixtures for LipflowKit's Swift unit tests (Core/ CTC prefix scoring, beam search,
tokens -> text), all computed with reference.py. Pure numpy: no model weights needed.

Usage (repo root, any env with numpy):
    python native/export/fixtures.py OUTDIR

Floats are float32 values written with the fewest digits that round-trip (parse as Double, then
convert to Float to get the exact float32). LOGZERO is -1e10. Token ids: blank = 0, eos = sos = V - 1.

1. ctc_prefix.json: CTCPrefixScorer on a random (T=30, V=12) log-prob matrix
    {"T", "V", "blank", "eos", "logzero",
     "logp": (T, V) CTC log-probabilities,
     "initial": {"r": (T, 2), "s": 0}           state of the empty prefix (sos): [r^n, r^b] per frame
     "steps": [ {
        "out_len": tokens after sos in every prefix of this step,
        "prefixes": [ {"yseq": [sos, ...], "from": null | [p, c]} ]
             the prefixes scored at this step. "from" [p, c]: prefix p of the previous step extended
             by token c, its state being CTCPrefixScorer.select(previous r, previous psi, previous
             ids, p, c); null: the initial state (step 0).
        "ids": (B, S) candidate tokens per prefix (S = 6; may include eos and blank),
        "psi": (B, V) log psi of every extension (LOGZERO where not scored, and for blank),
        "delta": (B, V) psi - s_prev,
        "r": (B, S, T, 2) state of each extension prefix + ids[b][j] } ]}
   CTC prefix scores must match within 1e-3 (DESIGN.md).

2. beam_toy.json: the whole beam search (beam 4, n-best 5, weights 0.9 / 0.1 / 0.3, pre-beam 6)
   with a random CTC matrix and toy decoder / LM step functions defined by small tables, so the
   Swift BeamSearch can be run against the same toy models:
    {"T", "V", "beam", "nbest", "dec_kv": [2, 1, 1], "lm_kv": [2, 1, 1],
     "ctc_logp": (T, V), "dec_tok": (V, V), "dec_hist": (V, V), "lm_tok": (V, V), "lm_prev": (V, V),
     "tokens": V strings (for text), "steps": steps run,
     "trace": per step {"step", "running": [{"yseq", "score"}], "ended": count so far},
     "hyps": the ended hypotheses, best first: [{"yseq", "score"}] (all of them),
     "texts": texts(hyps[:nbest])}
   Toy step functions (caches are (2, B, 1, P, 1): axis 0 = [token fed, its position], time axis 3):
     decoder(token, pos, self_kv, self_mask), per row b:
        s = (sum of self_kv[0, b, 0, k, 0] over the cached slots k with self_mask[0, k] == 0) mod V
        logp[b] = dec_tok[token[b]] + dec_hist[s]                      (one float32 add)
        new_kv[0, b, 0, 0, 0] = token[b];  new_kv[1, b, 0, 0, 0] = pos[0]
     lm(token, self_kv, self_mask), per row b, with P the number of cached slots:
        prev = self_kv[0, b, 0, P - 1, 0] if self_mask[0, P - 1] == 0 else 0
        logp[b] = lm_tok[token[b]] + lm_prev[prev]
        new_kv[0, b, 0, 0, 0] = token[b];  new_kv[1, b, 0, 0, 0] = 0
   So a wrong cache gather/append changes the scores. The fixture is checked to give the same
   n-best when the CTC matrix is perturbed by 1e-5, so float32 rounding differences don't flip it.

3. tokens_text.json: {"vocab": {id: token} (the real units used), "cases": [{"ids", "text"}]}
   ids start with sos (5048); text = the tokens after sos up to eos, '▁' -> space, whitespace
   collapsed (reference.text, as LipReader._clean).
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)

import reference as R  # noqa: E402

f32 = np.float32


def fl(a):
    """float32 array -> nested lists of Python floats with the shortest float32 round-trip repr."""
    a = np.asarray(a, f32)
    if a.ndim == 0:
        return float(np.format_float_positional(a[()], unique=True, trim="-"))
    return [fl(x) for x in a]


def log_softmax(x):
    x = np.asarray(x, np.float64)
    z = x - x.max(-1, keepdims=True)
    return (z - np.log(np.exp(z).sum(-1, keepdims=True))).astype(f32)


def ctc_matrix(rng, T, V, path):
    """Random CTC log-probs that loosely spell `path` (blank-separated), like a real encoder's."""
    logits = rng.normal(0, 1.5, (T, V))
    logits[:, 0] += 2.0                                     # blank is common
    for k, c in enumerate(path):
        t = int((k + 0.5) * T / len(path))
        logits[t:t + 2, c] += 5.0
    logits[:, V - 1] -= 3.0                                 # eos is not a CTC label
    return log_softmax(logits)


# -- 1. CTC prefix scoring --------------------------------------------------------------------------
def ctc_fixture():
    rng = np.random.default_rng(1)
    T, V = 30, 12
    eos = V - 1
    x = ctc_matrix(rng, T, V, [3, 5, 5, 2, 9])
    ctc = R.CTCPrefixScorer(x)
    r0, s0 = ctc.initial_state()
    # (prefix yseq, from) per step; ids per prefix. Covers: eos and blank among ids, a candidate
    # repeating the prefix's last token, and prefixes with a repeated token.
    plan = [
        ([([eos], None)], [[3, 5, 1, eos, 0, 7]]),
        ([([eos, 3], (0, 3)), ([eos, 5], (0, 5)), ([eos, 7], (0, 7))],
         [[3, 5, 4, 2, 9, eos], [5, 2, 3, 6, 1, 8], [7, 3, 5, 10, 2, 4]]),
        ([([eos, 3, 5], (0, 5)), ([eos, 5, 5], (1, 5)), ([eos, 5, 2], (1, 2))],
         [[5, 2, 9, 1, 3, eos], [5, 2, 9, 4, 6, 7], [9, 2, 5, 3, eos, 1]]),
        ([([eos, 5, 5, 2], (1, 2)), ([eos, 3, 5, 5], (0, 5))],
         [[9, 2, 3, 8, 10, eos], [2, 5, 9, 4, 1, 6]]),
    ]
    steps, prev = [], None
    for out_len, (prefixes, ids) in enumerate(plan):
        ids = np.array(ids, np.int64)
        if prev is None:
            r_prev, s_prev = r0[None], np.array([s0], f32)
        else:
            sel = [R.CTCPrefixScorer.select(prev["r"], prev["psi"], prev["ids"], p, c) for _, (p, c) in prefixes]
            r_prev, s_prev = np.stack([r for r, _ in sel]), np.array([s for _, s in sel], f32)
        last = np.array([y[-1] for y, _ in prefixes])
        psi, delta, r = ctc.score(r_prev, s_prev, last, ids, out_len)
        steps.append({"out_len": out_len,
                      "prefixes": [{"yseq": y, "from": None if f is None else list(f)} for y, f in prefixes],
                      "ids": ids.tolist(), "psi": fl(psi), "delta": fl(delta), "r": fl(r)})
        prev = {"r": r, "psi": psi, "ids": ids}
    return {"T": T, "V": V, "blank": R.BLANK, "eos": eos, "logzero": fl(R.LOGZERO), "logp": fl(x),
            "initial": {"r": fl(r0), "s": fl(s0)}, "steps": steps}


# -- 2. toy beam search -----------------------------------------------------------------------------
def toy_models(tables, V):
    dec_tok, dec_hist, lm_tok, lm_prev = (tables[k] for k in ("dec_tok", "dec_hist", "lm_tok", "lm_prev"))

    def decoder(token, pos, self_kv, self_mask):
        B = token.shape[0]
        real = self_mask[0] == 0
        logp = np.empty((B, V), f32)
        new = np.zeros((2, B, 1, 1, 1), f32)
        for b in range(B):
            s = int(self_kv[0, b, 0, real, 0].sum()) % V
            logp[b] = dec_tok[token[b, 0]] + dec_hist[s]
            new[0, b, 0, 0, 0], new[1, b, 0, 0, 0] = token[b, 0], pos[0]
        if real.any():   # the cache holds positions 0..P-1 in order
            assert np.array_equal(self_kv[1, :, 0, :, 0], np.broadcast_to(np.arange(self_kv.shape[3]), self_kv.shape[1:4:2]))
        return logp, new

    def lm(token, self_kv, self_mask):
        B = token.shape[0]
        logp = np.empty((B, V), f32)
        new = np.zeros((2, B, 1, 1, 1), f32)
        for b in range(B):
            prev = int(self_kv[0, b, 0, -1, 0]) if self_mask[0, -1] == 0 else 0
            logp[b] = lm_tok[token[b, 0]] + lm_prev[prev]
            new[0, b, 0, 0, 0] = token[b, 0]
        return logp, new

    return decoder, lm


def run_toy(ctc_logp, tables, V, trace=None):
    decoder, lm = toy_models(tables, V)

    def on_step(i, yseqs, scores, ended):
        if trace is not None:
            trace.append({"step": i, "running": [{"yseq": list(map(int, y)), "score": fl(s)} for y, s in zip(yseqs, scores)],
                          "ended": len(ended)})

    return R.beam_search(ctc_logp, decoder, lm, dec_kv=(2, 1, 1), lm_kv=(2, 1, 1), on_step=on_step)


def toy_fixture():
    T, V = 30, 12
    eos = V - 1
    tokens = ["<blank>", "\u2581A", "B", "\u2581C", "D", "\u2581E", "F", "\u2581G", "H", "\u2581I", "J", "<eos>"]
    for seed in range(1000, 1200):
        rng = np.random.default_rng(seed)
        path = list(rng.permutation(np.arange(1, V - 1))[:5])          # what the clip "says"
        ctc_logp = ctc_matrix(rng, T, V, path)
        # Toy decoder and LM that know the path's bigrams (sos -> path[0], ..., path[-1] -> eos), plus noise
        bigram = np.zeros((V, V))
        for a, b in zip([eos] + path, path + [eos]):
            bigram[a, b] = 1.0
        tables = {"dec_tok": log_softmax(rng.normal(0, 1.0, (V, V)) + 3.0 * bigram),
                  "dec_hist": log_softmax(rng.normal(0, 0.7, (V, V))),
                  "lm_tok": log_softmax(rng.normal(0, 1.0, (V, V)) + 2.0 * bigram),
                  "lm_prev": log_softmax(rng.normal(0, 0.7, (V, V)))}
        trace = []
        res = run_toy(ctc_logp, tables, V, trace)
        noisy = run_toy(ctc_logp + rng.uniform(-1e-5, 1e-5, ctc_logp.shape).astype(f32), tables, V)
        stable = [h.yseq for h in res.hyps] == [h.yseq for h in noisy.hyps]
        lengths = {len(h.yseq) for h in res.hyps}
        real = all(float(h.score) > -1e3 for h in res.hyps)   # no LOGZERO-scale scores (ties)
        texts = R.texts(res.hyps[:R.NBEST], tokens)
        if stable and real and 6 <= res.steps < T // 2 and len(res.hyps) >= 6 and len(lengths) >= 3 \
                and len(texts) == R.NBEST:
            break
    else:
        raise SystemExit("no stable toy setup found")
    return {"seed": seed, "T": T, "V": V, "beam": R.BEAM, "nbest": R.NBEST,
            "weights": {"decoder": fl(R.W_DEC), "ctc": fl(R.W_CTC), "lm": fl(R.W_LM)}, "pre_beam": R.PRE_BEAM,
            "dec_kv": [2, 1, 1], "lm_kv": [2, 1, 1], "ctc_logp": fl(ctc_logp),
            **{k: fl(v) for k, v in tables.items()}, "tokens": tokens, "steps": res.steps, "trace": trace,
            "hyps": [{"yseq": list(map(int, h.yseq)), "score": fl(h.score)} for h in res.hyps],
            "texts": texts}


# -- 3. tokens -> text ------------------------------------------------------------------------------
def text_fixture():
    units = os.path.join(ROOT, "lipflow", "unigram5000_units.txt")
    with open(units, encoding="utf-8") as f:
        tokens = ["<blank>"] + [line.split()[0] for line in f.read().splitlines()] + ["<eos>"]
    ix = {t: i for i, t in enumerate(tokens)}
    eos = len(tokens) - 1
    W = lambda *ts: [eos] + [ix[t] for t in ts]  # noqa: E731
    cases = [W("▁HAVE", "▁A", "▁GREAT", "▁WEEK", "<eos>"),
             W("▁YOUR", "▁DUTY", "<eos>", "▁THE"),                      # stops at eos
             W("▁AMERICA", "'", "S", "▁", "▁THE", "<eos>"),             # pieces; lone '▁'
             W("S", "▁THE", "▁", "▁", "<eos>"),                         # no leading '▁'
             W("<eos>"),                                                               # empty
             W("▁THE", "▁WEEK")]                                             # no eos at all
    used = sorted({i for c in cases for i in c})
    return {"vocab": {str(i): tokens[i] for i in used}, "sos": eos, "eos": eos,
            "cases": [{"ids": c, "text": R.text(c, tokens)} for c in cases]}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("outdir")
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    total = 0
    for name, make in (("ctc_prefix.json", ctc_fixture), ("beam_toy.json", toy_fixture),
                       ("tokens_text.json", text_fixture)):
        data = make()
        path = os.path.join(args.outdir, name)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, separators=(",", ":"))
            f.write("\n")
        size = os.path.getsize(path)
        total += size
        print(f"{path}: {size / 1e3:.1f} KB")
    print(f"total {total / 1e3:.1f} KB")


if __name__ == "__main__":
    main()
