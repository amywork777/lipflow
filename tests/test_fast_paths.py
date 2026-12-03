"""The beam search's fast paths (K/V caches, CTC scorer, early stopping) must give what upstream
ESPnet gives."""
from types import SimpleNamespace

import pytest
import torch

from espnet.nets.ctc_prefix_score import CTCPrefixScoreTH
from espnet.nets.pytorch_backend.lm.transformer import TransformerLM
from espnet.nets.pytorch_backend.transformer.decoder import Decoder
from espnet.nets.pytorch_backend.transformer.mask import subsequent_mask


def test_decoder_key_value_cache_matches_full_recompute():
    torch.manual_seed(0)
    dec = Decoder(50, attention_dim=32, attention_heads=4, linear_units=64, num_blocks=3).eval()
    B, L = 3, 12
    mem = torch.randn(1, 20, 32).expand(B, 20, 32)  # broadcast over the beam, as in beam search
    ys = torch.randint(1, 49, (B, L))
    with torch.inference_mode():
        old = new = None
        for t in range(1, L + 1):
            a, old = dec.forward_one_step(ys[:, :t], subsequent_mask(t).unsqueeze(0), mem, cache=old)
            b, new = dec.forward_step(ys[:, :t], new, mem)
            torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-5)
        # batch_score/score: the beam search API, state per hypothesis
        states = [None] * B
        for t in range(1, L + 1):
            logp, states = dec.batch_score(ys[:, :t], states, mem)
        single, state = None, None
        for t in range(1, L + 1):
            single, state = dec.score(ys[0, :t], state, mem[0])
        torch.testing.assert_close(single, logp[0], atol=1e-5, rtol=1e-5)
        assert states[0][0].shape == (2, 4, L, 8)  # (k/v, heads, time, d_k)


@pytest.mark.parametrize("pos_enc", ["none", "sinusoidal"])
def test_lm_key_value_cache_matches_full_recompute(pos_enc):
    torch.manual_seed(0)
    args = SimpleNamespace(layer=3, unit=64, att_unit=32, embed_unit=16, head=4, dropout_rate=0.0,
                           att_dropout_rate=0.0, emb_dropout_rate=0.0, tie_weights=False, pos_enc=pos_enc)
    lm = TransformerLM(50, args).eval()
    assert lm._steppable()
    B, L = 4, 10
    ys = torch.randint(1, 49, (B, L))
    with torch.inference_mode():
        states = [None] * B
        for t in range(1, L + 1):
            logp, states = lm.batch_score(ys[:, :t], states, None)
            emb = lm.embed(ys[:, :t])
            h, _, _ = lm.encoder.forward_one_step(emb, lm._target_mask(ys[:, :t]))
            torch.testing.assert_close(logp, lm.decoder(h[:, -1]).log_softmax(-1), atol=1e-5, rtol=1e-5)


def _run_ctc(fast, logp, steps, B, snum, seed):
    CTCPrefixScoreTH.fast = fast
    try:
        T, O = logp.shape[1:]
        eos = O - 1
        sc = CTCPrefixScoreTH(logp.clone(), torch.tensor([T]), 0, eos)
        g = torch.Generator().manual_seed(seed)
        y = torch.full((B, 1), eos)
        state, outs = None, []
        for step in range(steps):
            ids = torch.stack([torch.randperm(O - 1, generator=g)[:snum] + 1 for _ in range(B)])
            if step % 2 == 1:
                ids[:, 0] = y[:, -1].clamp(min=1)  # the last label again: the blank-separated case
            if step == 2:
                ids[0, 1] = eos
            scores, st = sc(y, state, ids)
            outs.append(scores)
            new = ids[torch.arange(B), torch.randint(0, snum, (B,), generator=g)]
            r, log_psi, fmin, fmax, idmap = st
            sel = [(r[:, :, i, idmap[i, new[i]]], log_psi[i, new[i]].expand(O)) for i in range(B)]
            state = (torch.stack([s[0] for s in sel], 2), torch.stack([s[1] for s in sel]), fmin, fmax)
            y = torch.cat([y, new.unsqueeze(1)], 1)
        return outs
    finally:
        CTCPrefixScoreTH.fast = True


@pytest.mark.parametrize("seed", [0, 1])
def test_fast_ctc_prefix_scores_match_upstream(seed):
    torch.manual_seed(seed)
    logp = torch.randn(1, 40, 30).log_softmax(-1)
    fast = _run_ctc(True, logp, steps=8, B=3, snum=5, seed=seed)
    slow = _run_ctc(False, logp, steps=8, B=3, snum=5, seed=seed)
    for a, b in zip(fast, slow):
        assert torch.equal(a > -1e9, b > -1e9)
        keep = a > -1e9
        torch.testing.assert_close(a[keep], b[keep], atol=1e-4, rtol=1e-5)


@pytest.mark.parametrize("nbest", [1, 3])
def test_settled_search_returns_the_same_nbest(nbest):
    from espnet.nets.batch_beam_search import BatchBeamSearch
    from espnet.nets.pytorch_backend.ctc import CTC
    from espnet.nets.scorers.ctc import CTCPrefixScorer
    torch.manual_seed(3)
    V = 12
    dec = Decoder(V, attention_dim=16, attention_heads=2, linear_units=32, num_blocks=2).eval()
    with torch.no_grad():
        dec.output_layer.bias[V - 1] += 3.0  # end sentences now and then, like a trained model
    args = SimpleNamespace(layer=2, unit=32, att_unit=16, embed_unit=8, head=2, dropout_rate=0.0,
                           att_dropout_rate=0.0, emb_dropout_rate=0.0, tie_weights=False, pos_enc="none")
    lm = TransformerLM(V, args).eval()
    ctc = CTC(V, 16, 0.0, reduce=True).eval()
    weights = {"decoder": 0.9, "ctc": 0.1, "lm": 0.3, "length_bonus": 0.0}
    saved = 0
    for trial in range(4):
        x = torch.randn(25, 16) * 3
        results, steps = [], []
        for limit in (0, nbest):
            beam = BatchBeamSearch(scorers={"decoder": dec, "ctc": CTCPrefixScorer(ctc, V - 1), "lm": lm},
                                   weights=weights, beam_size=4, vocab_size=V, sos=V - 1, eos=V - 1,
                                   pre_beam_score_key="decoder").eval()
            n, search = [0], beam.search
            beam.search = lambda *a, **k: (n.__setitem__(0, n[0] + 1), search(*a, **k))[1]
            with torch.inference_mode():
                results.append(beam(x, nbest=limit)[:nbest])
            steps.append(n[0])
        full, settled = results
        assert [h.yseq.tolist() for h in full] == [h.yseq.tolist() for h in settled]
        assert [float(h.score) for h in full] == [float(h.score) for h in settled]
        saved += steps[0] - steps[1]
    assert saved > 0  # it really did stop early


def test_shared_memory_attention_matches_materialised_memory():
    from espnet.nets.pytorch_backend.transformer.attention import MultiHeadedAttention
    torch.manual_seed(0)
    att = MultiHeadedAttention(4, 32, 0.0).eval()
    q = torch.randn(5, 1, 32)
    mem = torch.randn(1, 30, 32)
    with torch.inference_mode():
        shared = att(q, mem.expand(5, 30, 32), mem.expand(5, 30, 32), None)  # as in beam search
        attn_shared = att.attn.clone()
        if hasattr(att, "_mem_kv"):
            del att._mem_kv
        full = mem.expand(5, 30, 32).contiguous()
        plain = att(q, full, full, None)  # the ordinary path
    torch.testing.assert_close(shared, plain, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(attn_shared, att.attn, atol=1e-6, rtol=1e-5)
