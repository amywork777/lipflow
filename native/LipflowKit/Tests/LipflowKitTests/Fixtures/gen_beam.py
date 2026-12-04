"""Toy beam-search fixtures from the repo's own ESPnet `BatchBeamSearch`, configured as
`lipflow/vsr.py` does (weights decoder 0.9 / ctc 0.1 / lm 0.3 / length bonus 0, pre-beam on the
decoder, maxlen = T, nbest early stop), with a small vocabulary.

Run from the repo root with the app's env:
    .venv/bin/python native/LipflowKit/Tests/LipflowKitTests/Fixtures/gen_beam.py

The decoder and the LM are stand-ins whose log-probabilities depend on the whole prefix (seeded by
it); every row they return is recorded in the fixture, keyed by the prefix, so the Swift test can
replay them exactly (its step models recover the prefix from their K/V cache, which also checks
the cache's gather/append). The CTC log-probabilities are random but peaked along a token path.

espnet_beam_hashed.json holds cases at the real vocabulary size (5049) whose scores are integer hashes of
the prefix (FNV-1a, multiples of 1/256, exact in float32), reimplemented in the Swift test, so
nothing but the expected n-best is stored. Their many equal decoder scores exercise
`torch.topk`'s tie order in the pre-beam.
"""
import json
import os
import sys
import zlib

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", "..", "..", ".."))
sys.path.insert(0, ROOT)

from espnet.nets.batch_beam_search import BatchBeamSearch  # noqa: E402
from espnet.nets.scorer_interface import BatchScorerInterface  # noqa: E402
from espnet.nets.scorers.ctc import CTCPrefixScorer  # noqa: E402
from espnet.nets.scorers.length_bonus import LengthBonus  # noqa: E402


def f32(v):
    """The shortest decimal that reads back as the same float32 (halves the JSON size)."""
    return float(repr(np.float32(v)))


class ToyScorer(BatchScorerInterface, torch.nn.Module):
    """Log-probabilities seeded by the prefix: peaked on a few tokens, eos likelier with length."""

    def __init__(self, vocab, salt, eos_after, sharp):
        super().__init__()
        self.vocab, self.salt, self.eos_after, self.sharp = vocab, salt, eos_after, sharp
        self.table = {}

    def row(self, prefix):
        key = " ".join(str(t) for t in prefix)
        if key not in self.table:
            rng = np.random.default_rng(zlib.crc32(f"{self.salt}:{key}".encode()))
            logits = rng.normal(0, self.sharp, self.vocab)
            logits[self.vocab - 1] += 1.5 * (len(prefix) - self.eos_after)
            logits[0] -= 4.0  # blank: unlikely, as from a real decoder
            row = torch.log_softmax(torch.tensor(logits, dtype=torch.float32), -1)
            self.table[key] = row
        return self.table[key]

    def batch_score(self, ys, states, xs):
        return torch.stack([self.row(y.tolist()) for y in ys]), [None] * len(ys)

    def score(self, y, state, x):
        return self.row(y.tolist()), None


class _CTC(torch.nn.Module):
    def log_softmax(self, x):
        return torch.log_softmax(x, dim=-1)


def run_case(seed, T, V, path, use_lm, eos_after, beam=4, nbest=5):
    rng = np.random.default_rng(seed)
    eos = V - 1
    # CTC logits peaked on `path`, spread over the frames with blanks between
    logits = rng.normal(0, 1.0, (T, V))
    slots = np.linspace(0, T, len(path) + 1).astype(int)
    for k, tok in enumerate(path):
        for t in range(slots[k], slots[k + 1]):
            logits[t, tok if t < (slots[k] + slots[k + 1] + 1) // 2 else 0] += 4.0
    x = torch.tensor(logits, dtype=torch.float32)
    dec = ToyScorer(V, f"dec{seed}", eos_after, 1.6)
    lm = ToyScorer(V, f"lm{seed}", eos_after + 1, 1.2) if use_lm else None
    scorers = {"decoder": dec, "ctc": CTCPrefixScorer(_CTC(), eos), "lm": lm, "length_bonus": LengthBonus(V)}
    search = BatchBeamSearch(beam_size=beam, vocab_size=V,
                             weights=dict(decoder=0.9, ctc=0.1, lm=0.3 if use_lm else 0.0, length_bonus=0.0),
                             scorers=scorers, sos=eos, eos=eos, token_list=None, pre_beam_score_key="decoder")
    with torch.no_grad():
        hyps = search(x, nbest=nbest)
    ctc_logp = torch.log_softmax(x, -1)
    return {
        "seed": seed, "frames": T, "vocab": V, "eos": eos, "beam": beam, "nbest": nbest, "useLM": use_lm,
        "ctcLogp": [f32(v) for v in ctc_logp.reshape(-1).tolist()],
        "decoder": {k: [f32(v) for v in r.tolist()] for k, r in dec.table.items()},
        "lm": {k: [f32(v) for v in r.tolist()] for k, r in lm.table.items()} if lm else {},
        "expected": [{"yseq": [int(t) for t in h.yseq.tolist()], "score": f32(h.score),
                      "decoder": f32(h.scores["decoder"]), "ctc": f32(h.scores["ctc"]),
                      "lm": f32(h.scores["lm"]) if use_lm else 0.0} for h in hyps],
    }


FNV_OFFSET, FNV_PRIME = 2166136261, 16777619


def fnv(h, x):
    """FNV-1a over the 4 little-endian bytes of x (numpy uint64 arrays or ints)."""
    x = np.asarray(x, dtype=np.int64) & 0xFFFFFFFF
    h = np.asarray(h, dtype=np.uint64)
    for k in range(4):
        h = h ^ ((x >> (8 * k)) & 0xFF).astype(np.uint64)
        h = (h * np.uint64(FNV_PRIME)) & np.uint64(0xFFFFFFFF)
    return h


def hashed_row(salt, prefix, V, eos_after):
    """Scores of every token after `prefix` (sos included): -(h % 4096) / 256; eos is likelier
    once the prefix is eos_after long; blank is 8 lower."""
    h = fnv(FNV_OFFSET, salt)
    for t in prefix:
        h = fnv(h, t)
    hv = fnv(h, np.arange(V))
    row = -(hv % 4096).astype(np.float64) / 256
    row[V - 1] = -float(hv[V - 1] % 512) / 256 - 1.5 * max(0, eos_after - len(prefix))
    row[0] -= 8
    return row


def hashed_ctc(salt, T, V, path):
    """CTC scores (not normalised, which the prefix scorer does not need): -(h % 2048) / 128 - 6,
    and -(h % 64) / 128 on a token path with blanks between."""
    x = np.zeros((T, V))
    slots = np.linspace(0, T, len(path) + 1).astype(int)
    for t in range(T):
        hv = fnv(fnv(fnv(FNV_OFFSET, salt), t), np.arange(V))
        x[t] = -(hv % 2048).astype(np.float64) / 128 - 6
        k = np.searchsorted(slots, t, side="right") - 1
        tok = path[k] if t < (slots[k] + slots[k + 1] + 1) // 2 else 0
        x[t, tok] = -float(hv[tok] % 64) / 128
    return x


class HashedScorer(BatchScorerInterface, torch.nn.Module):
    def __init__(self, vocab, salt, eos_after):
        super().__init__()
        self.vocab, self.salt, self.eos_after = vocab, salt, eos_after

    def batch_score(self, ys, states, xs):
        rows = [hashed_row(self.salt, y.tolist(), self.vocab, self.eos_after) for y in ys]
        return torch.tensor(np.stack(rows), dtype=torch.float32), [None] * len(ys)


class _Identity(torch.nn.Module):
    def log_softmax(self, x):
        return x


def run_hashed(salt, T, V, path, eos_after, beam=4, nbest=5):
    eos = V - 1
    x = torch.tensor(hashed_ctc(salt + 2, T, V, path), dtype=torch.float32)
    scorers = {"decoder": HashedScorer(V, salt, eos_after), "ctc": CTCPrefixScorer(_Identity(), eos),
               "lm": HashedScorer(V, salt + 1, eos_after + 1), "length_bonus": LengthBonus(V)}
    search = BatchBeamSearch(beam_size=beam, vocab_size=V,
                             weights=dict(decoder=0.9, ctc=0.1, lm=0.3, length_bonus=0.0),
                             scorers=scorers, sos=eos, eos=eos, token_list=None, pre_beam_score_key="decoder")
    with torch.no_grad():
        hyps = search(x, nbest=nbest)
    return {"salt": salt, "frames": T, "vocab": V, "path": path, "eosAfter": eos_after, "beam": beam,
            "nbest": nbest,
            "expected": [{"yseq": [int(t) for t in h.yseq.tolist()], "score": f32(h.score),
                          "decoder": f32(h.scores["decoder"]), "ctc": f32(h.scores["ctc"]),
                          "lm": f32(h.scores["lm"])} for h in hyps]}


def main():
    hashed = [run_hashed(100, T=24, V=5049, path=[120, 4410, 77, 77, 2051, 3999], eos_after=7),
              run_hashed(200, T=12, V=5049, path=[15, 900, 4321], eos_after=4),
              run_hashed(300, T=4, V=700, path=[3, 650], eos_after=9)]  # reaches maxlen
    with open(os.path.join(HERE, "espnet_beam_hashed.json"), "w") as f:
        json.dump({"cases": hashed}, f)
    for c in hashed:
        print("hashed", c["salt"], [(h["yseq"], h["score"]) for h in c["expected"][:2]], len(c["expected"]))

    cases = [
        run_case(1, T=14, V=18, path=[3, 7, 7, 12, 5], use_lm=True, eos_after=6),  # settles early
        run_case(2, T=3, V=12, path=[4, 9], use_lm=True, eos_after=8),  # reaches maxlen: eos appended
        run_case(3, T=16, V=14, path=[2, 5, 11, 2], use_lm=False, eos_after=5),  # no LM
    ]
    with open(os.path.join(HERE, "espnet_beam_toy.json"), "w") as f:
        json.dump({"cases": cases}, f)
    for c in cases:
        print(c["seed"], len(c["decoder"]), "decoder rows", [(h["yseq"], round(h["score"], 3)) for h in c["expected"][:2]])


if __name__ == "__main__":
    main()
