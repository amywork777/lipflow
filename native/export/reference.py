"""Reference joint CTC/attention beam search over the exported step models: the spec for Swift.

This is ESPnet's `BatchBeamSearch` exactly as `lipflow/vsr.py` configures it (with the lipflow
"settled" early stop), rewritten in plain numpy over the three models of the Core ML contract
(native/DESIGN.md). Given the same model outputs it returns the same n-best as
`LipReader.beam_search(enc, nbest=5)`: checked on the 38 benchmark sentences by
`check_coreml.py --backend torch`.

Settings: beam 4; score = 0.9 * decoder + 0.1 * CTC + 0.3 * LM (no length bonus); the CTC
prefix scorer only scores the 6 best tokens of the decoder per hypothesis (plus <eos>, see
`CTCPrefixScorer.score`); at most maxlen = min(T, MAX_LEN) steps; stop early when the n-best is
settled or `end_detect` fires. Everything is float32 except where noted (a few comparisons and one
running sum are done in float64, as ESPnet does).

The models are passed in as step functions (numpy in, numpy out), so the same search runs on
PyTorch (modules.TorchSteps) or Core ML (check_coreml.py):

    decoder(token, pos, self_kv, self_mask) -> (logp, new_kv)
        token (B, 1) int32: last token of each hypothesis; pos (1,) int32: its position (0 = sos)
        self_kv (12, B, 12, P, 64), self_mask (1, P) float32 -> logp (B, V), new_kv (12, B, 12, 1, 64)
        (the encoder memory, mem_kv, is the same for the whole utterance: the caller binds it)
    lm(token, self_kv, self_mask) -> (logp, new_kv)
        self_kv (32, B, 8, P, 64) -> logp (B, V), new_kv (32, B, 8, 1, 64)

Key/value caches: hypothesis b's cache holds the keys/values of every token it has fed so far
(sos included). At step 0 there is no earlier position, so the cache is one zero padding slot with
self_mask -1e4; it is dropped after that step. After each step, the caches of the surviving
hypotheses are gathered from their parent rows and this step's new_kv (of the parent row) is
appended along the time axis (axis 3).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np

f32 = np.float32

BEAM = 4
NBEST = 5
PRE_BEAM = int(1.5 * BEAM)          # 6 tokens per hypothesis get CTC prefix scores
W_DEC = f32(1.0 - 0.1)              # decoder weight 0.9
W_CTC = f32(0.1)
W_LM = f32(0.3)
BLANK = 0                           # CTC blank; sos = eos = V - 1
LOGZERO = f32(-1e10)                # "log 0" of the CTC scorer
MASK_PAD = f32(-1e4)                # self_mask of a padding slot
MAX_LEN = 512                       # step limit: the decoder's position table / the models' P range
END_M, END_D = 3, float(np.log(1 * np.exp(-10)))   # end_detect(M=3, D_end=log(e^-10) = -10.0)
SETTLE_MARGIN = 0.01                # BeamSearch.SETTLE_MARGIN
DEC_KV = (12, 12, 64)               # cache shape without batch and time: (2 * layers, heads, d_k)
LM_KV = (32, 8, 64)

Decoder = Callable[[np.ndarray, np.ndarray, np.ndarray, np.ndarray], "tuple[np.ndarray, np.ndarray]"]
LM = Callable[[np.ndarray, np.ndarray, np.ndarray], "tuple[np.ndarray, np.ndarray]"]


# -- numerics (float32, the formulas torch uses) ----------------------------------------------------
def log_add(a, b):
    """log(e^a + e^b), elementwise: max + log1p(exp(-|a - b|)) (torch.logaddexp)."""
    return np.maximum(a, b) + np.log1p(np.exp(-np.abs(a - b)))


def log_sum(x, axis):
    """log(sum(e^x)) along axis: log(sum(exp(x - max))) + max (torch.logsumexp)."""
    m = np.max(x, axis=axis, keepdims=True)
    return np.log(np.sum(np.exp(x - m), axis=axis)) + np.squeeze(m, axis=axis)


def top_k(x, k):
    """Indices of the k largest entries of a 1-D array, best first (ties: lower index first)."""
    return np.argsort(-x, kind="stable")[:k]


# -- CTC prefix scoring -----------------------------------------------------------------------------
class CTCPrefixScorer:
    """CTC prefix scores of candidate extensions (ESPnet CTCPrefixScoreTH._call_fast, one utterance).

    For a prefix g (the tokens after sos), its state over the T frames is
        r[t, 0] = r^n_t(g): log p(frames 0..t emit g, the last frame on g's last token)
        r[t, 1] = r^b_t(g): log p(frames 0..t emit g, the last frame on blank)
    and its score s = log psi(g): log p(some prefix of the frames emits g, then anything follows),
    or, for g + eos, log p(all frames emit exactly g) = log(r^n_{T-1} + r^b_{T-1}).
    The beam search adds W_CTC * (psi(g + c) - psi(g)) for each candidate token c.
    """

    def __init__(self, logp: np.ndarray):
        self.x = np.asarray(logp, f32)               # (T, V) CTC log-probabilities (log-softmax)
        self.T, self.V = self.x.shape
        self.eos = self.V - 1

    def initial_state(self):
        """State of the empty prefix (just sos): r^n = log 0, r^b_t = sum of log p(blank) up to t
        (accumulated in float64, as torch.cumsum does on the CPU), score 0."""
        r = np.full((self.T, 2), LOGZERO, f32)
        r[:, 1] = np.cumsum(self.x[:, BLANK].astype(np.float64)).astype(f32)
        return r, f32(0.0)

    def score(self, r_prev: np.ndarray, s_prev: np.ndarray, last: np.ndarray, ids: np.ndarray, out_len: int):
        """Score extensions of B prefixes that all have out_len tokens after sos.

        r_prev (B, T, 2), s_prev (B,): the prefixes' states; last (B,): their last token (sos at
        the start); ids (B, S): the candidate tokens of each prefix (S = PRE_BEAM, distinct).
        Returns
            psi (B, V): log psi(prefix + c). Real values for c in ids and for c = eos (always
                scored, even outside ids); LOGZERO for every other token and for blank.
            delta (B, V): psi - s_prev[:, None], what the beam search adds (times W_CTC).
            r (B, S, T, 2): the state of each extension prefix + ids[b, j].
        """
        T, x = self.T, self.x
        B, S = ids.shape
        xc = x[:, ids]                                    # (T, B, S) log p(c) per frame
        xb = x[:, BLANK][:, None, None]                   # (T, 1, 1) log p(blank)
        r_sum = log_sum(r_prev, axis=2).T                 # (T, B) log(r^n + r^b) of each prefix
        # log_phi[t]: the prefix is complete by frame t and c may start at t + 1. When c repeats the
        # prefix's last token, CTC needs a blank in between, so only r^b counts.
        log_phi = np.repeat(r_sum[:, :, None], S, axis=2)  # (T, B, S)
        for b, j in zip(*np.nonzero(ids == last[:, None])):
            log_phi[:, b, j] = r_prev[b, :, 1]

        rn = np.full((T, B, S), LOGZERO, f32)             # r^n of the extensions
        rb = np.full((T, B, S), LOGZERO, f32)             # r^b of the extensions
        if out_len == 0:
            rn[0] = xc[0]                                 # c emitted on frame 0
        start = max(out_len, 1)                           # a prefix of n tokens needs >= n frames
        for t in range(start, T):
            rn[t] = log_add(rn[t - 1], log_phi[t - 1]) + xc[t]
            rb[t] = log_add(rn[t - 1], rb[t - 1]) + xb[t]

        # psi: sum over the frame t where c starts (prefix done by t - 1, c on t), plus c on frame
        # start - 1 (only possible from frame 0, i.e. when the prefix is empty)
        starts = log_phi[start - 1:T - 1] + xc[start:T]   # (T - start, B, S)
        psi_ids = log_sum(np.concatenate([starts, rn[start - 1][None]], axis=0), axis=0)   # (B, S)
        psi = np.full((B, self.V), LOGZERO, f32)
        psi[np.arange(B)[:, None], ids] = psi_ids
        psi[:, self.eos] = r_sum[T - 1]                   # prefix + eos: the prefix explains every frame
        psi[:, BLANK] = LOGZERO                           # blank is never a token
        delta = psi - s_prev[:, None]
        return psi, delta, np.stack([rn, rb], axis=-1).transpose(1, 2, 0, 3)

    @staticmethod
    def select(r_ext: np.ndarray, psi: np.ndarray, ids: np.ndarray, b: int, c: int):
        """State (r, s) of prefix b extended by token c. A token outside ids (only <eos> in practice,
        which ends the hypothesis anyway) takes the last column, as ESPnet does (scoring_idmap -1)."""
        cols = np.nonzero(ids[b] == c)[0]
        j = int(cols[0]) if len(cols) else ids.shape[1] - 1
        return r_ext[b, j], psi[b, c]


# -- beam search ------------------------------------------------------------------------------------
@dataclass
class Hyp:
    yseq: list               # sos, the tokens, and eos once ended
    score: np.float32        # weighted total


@dataclass
class Result:
    hyps: list = field(default_factory=list)   # ended hypotheses, best first (stable sort)
    steps: int = 0                             # decoding steps run


def end_detect(ended: "list[Hyp]", i: int) -> bool:
    """ESPnet end_detect: stop when, for each of the M lengths i, i-1, i-2 (counted with sos and
    eos), the best ended hypothesis of that length is more than |D_end| below the best overall."""
    if not ended:
        return False
    best = max(float(h.score) for h in ended)
    count = 0
    for m in range(END_M):
        same = [float(h.score) for h in ended if len(h.yseq) == i - m]
        if same and max(same) - best < END_D:
            count += 1
    return count == END_M


def settled(running_scores: np.ndarray, ended: "list[Hyp]", nbest: int) -> bool:
    """True when no running hypothesis can still enter the n-best ended ones: every step only adds
    non-positive terms (log-probabilities times non-negative weights, CTC prefix scores never
    increase), so a running score below the nbest-th ended score (minus a float margin) stays below."""
    if len(ended) < nbest:
        return False
    if len(running_scores) == 0:
        return True
    kth = sorted((float(h.score) for h in ended), reverse=True)[nbest - 1]
    return float(np.max(running_scores)) < kth - SETTLE_MARGIN


def beam_search(ctc_logp: np.ndarray, decoder: Decoder, lm: LM, beam: int = BEAM, nbest: int = NBEST,
                max_len: int = MAX_LEN, dec_kv: tuple = DEC_KV, lm_kv: tuple = LM_KV,
                on_step: "Callable | None" = None) -> Result:
    """Joint CTC/attention/LM beam search for one utterance.

    ctc_logp (T, V): the encoder's CTC log-probabilities. decoder, lm: step functions (module doc).
    dec_kv, lm_kv: their cache shapes without batch and time. on_step(i, yseqs, scores, ended), if
    given, sees the running and ended hypotheses after each step (for tests).
    Returns the ended hypotheses, best first; `texts(result.hyps[:nbest], tokens)` gives the n-best
    strings (LipReader.beam_search returns those, de-duplicated). nbest only sets the early stop.
    """
    T, V = ctc_logp.shape
    sos = eos = V - 1
    maxlen = min(T, max_len)
    ctc = CTCPrefixScorer(ctc_logp)
    r0, s0 = ctc.initial_state()

    # Running hypotheses, row b of every array belongs to yseqs[b]
    yseqs = [[sos]]
    scores = np.zeros(1, f32)
    ctc_r, ctc_s = r0[None], np.array([s0], f32)                  # (B, T, 2), (B,)
    dkv = np.zeros((dec_kv[0], 1, dec_kv[1], 1, dec_kv[2]), f32)   # one padding slot
    lkv = np.zeros((lm_kv[0], 1, lm_kv[1], 1, lm_kv[2]), f32)
    mask = np.full((1, 1), MASK_PAD, f32)
    ended: list[Hyp] = []
    i = 0
    for i in range(maxlen):
        last = np.array([y[-1] for y in yseqs], np.int32)

        # 1. decoder and LM over the full vocabulary
        dec_logp, dec_new = decoder(last[:, None], np.array([i], np.int32), dkv, mask)
        lm_logp, lm_new = lm(last[:, None], lkv, mask)

        # 2. pre-beam: the 6 best tokens of the decoder alone, per hypothesis
        ids = np.stack([top_k(row, PRE_BEAM) for row in dec_logp])

        # 3. CTC prefix scores of those (and of eos); every other token gets ~LOGZERO
        psi, ctc_delta, r_ext = ctc.score(ctc_r, ctc_s, last, ids, out_len=i)

        # 4. weighted sum plus the running score, in this order (float32)
        w = W_DEC * dec_logp
        w += W_LM * lm_logp
        w += W_CTC * ctc_delta
        w += scores[:, None]

        # 5. global top-beam over (hypothesis, token), best first
        best = top_k(w.reshape(-1), beam)
        parents, tokens = best // V, best % V

        # 6. hypotheses ending in eos (all of them at the last step) move to `ended`, in rank order
        keep = []
        for b, c in zip(parents.tolist(), tokens.tolist()):
            y = yseqs[b] + [c]
            if c == eos or i == maxlen - 1:
                ended.append(Hyp(y if c == eos else y + [eos], w[b, c]))
            else:
                keep.append((b, c))

        # 7. the survivors: scores, CTC states, and K/V caches gathered from the parent rows with
        #    this step's keys/values appended (the step-0 padding slot is dropped)
        rows = np.array([b for b, _ in keep], np.int64)
        yseqs = [yseqs[b] + [c] for b, c in keep]
        scores = np.array([w[b, c] for b, c in keep], f32)
        states = [CTCPrefixScorer.select(r_ext, psi, ids, b, c) for b, c in keep]
        if keep:
            ctc_r = np.stack([r for r, _ in states])
            ctc_s = np.array([s for _, s in states], f32)
            if i == 0:
                dkv, lkv = dec_new[:, rows], lm_new[:, rows]
            else:
                dkv = np.concatenate([dkv[:, rows], dec_new[:, rows]], axis=3)
                lkv = np.concatenate([lkv[:, rows], lm_new[:, rows]], axis=3)
            mask = np.zeros((1, dkv.shape[3]), f32)

        if on_step is not None:
            on_step(i, yseqs, scores, ended)

        # 8. stop when the n-best can't change, at end_detect, or when nothing is left running
        if nbest > 0 and settled(scores, ended, nbest):
            break
        if end_detect(ended, i):
            break
        if not keep:
            break

    hyps = sorted(ended, key=lambda h: float(h.score), reverse=True)   # stable: ties keep rank order
    return Result(hyps, i + 1)


def text(yseq, tokens: "list[str]") -> str:
    """Token ids (sos first) -> text: the tokens after sos up to eos, '▁' -> space, whitespace collapsed."""
    eos = len(tokens) - 1
    out = []
    for t in yseq[1:]:
        if t == eos:
            break
        out.append(tokens[t])
    return " ".join("".join(out).replace("▁", " ").split())


def texts(hyps: "list[Hyp]", tokens: "list[str]") -> "list[str]":
    """Distinct texts of hyps, in order (LipReader.beam_search's n-best)."""
    out = []
    for h in hyps:
        t = text(h.yseq, tokens)
        if t not in out:
            out.append(t)
    return out


def read_tokens(path: str) -> "list[str]":
    """tokens.txt: one token per line, id = line number."""
    with open(path, encoding="utf-8") as f:
        lines = f.read().split("\n")
    return lines[:-1] if lines and lines[-1] == "" else lines
