"""Exportable PyTorch wrappers for the Core ML model contract in native/DESIGN.md.

Modules with explicit tensor inputs and outputs, built from a loaded `LipReader`'s weights
(nothing is retrained or copied; the wrappers hold references to the LipReader's own modules):

    BucketedEncoderExport  frames (1, 1, Tb, 88, 88), length (1,) int32
                                                              -> ctc_logp (1, Tb, V), mem_kv (12, 12, Tb, 64)
                   (the exported encoder: a clip of `length` frames zero-padded to one of ENCODER_BUCKETS,
                   padding masked; EncoderExport is the same unpadded, the reference it is checked against)
    EncoderExport  frames (1, 1, T, 88, 88)                  -> ctc_logp (1, T, V), mem_kv (12, 12, T, 64)
    DecoderStep    token (B, 1) int32, pos (1,) int32,
                   self_kv (12, B, 12, P, 64), self_mask (1, P),
                   mem_kv (12, 12, T, 64)                     -> logp (B, V), new_kv (12, B, 12, 1, 64)
    LMStep         token (B, 1) int32, self_kv (32, B, 8, P, 64),
                   self_mask (1, P)                           -> logp (B, V), new_kv (32, B, 8, 1, 64)

Key/value layout everywhere: axis 0 = 2 * layer + (0 for keys, 1 for values); then batch (not for
mem_kv, which every hypothesis shares), head, time, d_k. `self_mask` is added to the attention
scores of the cached positions: 0 for real positions, -1e4 for padding (the first step passes one
zero padding slot, because Core ML has no zero-length dimensions). The newest position is always
attended to.

They compute exactly what ESPnet's cached decoding computes (`Decoder.forward_step`,
`TransformerLM.batch_score`, `MultiHeadedAttention.forward_step` / `_attend_shared`), using only
trace-friendly ops: no Python control flow on tensor values, no in-place outputs, no
`subsequent_mask` (`tril(out=)`), and -1e4 instead of float32-min mask fills (fp16-safe).
"""
from __future__ import annotations

import math
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

V = 5049            # vocabulary: <blank>, 5047 units, <eos>
D_K = 64            # per-head width, decoder and LM
DEC_HEADS = 12
DEC_LAYERS = 6
LM_HEADS = 8
LM_LAYERS = 16
MAX_FRAMES = 1500   # T upper bound (60 s at 25 fps): size of the encoder's relative-position table
MAX_LEN = 512       # P upper bound; the decoder's position table has MAX_LEN rows (positions 0..511)
MASK_PAD = -1e4     # self_mask value of a padding slot
MIN_FRAMES = 8      # T lower bound

# The encoder's enumerated input lengths (frames at 25 fps). A clip of T frames is zero-padded to the
# smallest bucket >= T and the model masks the padding (BucketedEncoderExport), so the Neural Engine
# gets a fixed shape. Steps of 32 frames (1.28 s) up to 256 (10 s), where almost every dictation
# falls, so a clip there pays at most 31 padded frames; then about +20% per step up to the 60 s limit.
ENCODER_BUCKETS = (32, 64, 96, 128, 160, 192, 224, 256, 320, 384, 448, 512, 640, 768, 1024, 1500)
DEFAULT_BUCKET = 128   # the model's default shape (~5 s, the commonest length on the benchmark)
KEY_PAD = -1e4         # attention score of a padded key (exp underflows to exactly 0, fp16-safe)


def bucket_for(t: int) -> int:
    """The smallest encoder bucket >= t frames."""
    if not MIN_FRAMES <= t <= MAX_FRAMES:
        raise ValueError(f"the encoder takes {MIN_FRAMES} to {MAX_FRAMES} frames, got {t}")
    return next(b for b in ENCODER_BUCKETS if b >= t)


def pad_frames(frames: np.ndarray, bucket: "int | None" = None) -> "tuple[np.ndarray, np.ndarray]":
    """(1, 1, T, 88, 88) normalised frames -> the encoder's inputs for its bucket: frames zero-padded
    to (1, 1, Tb, 88, 88) and length (1,) int32 = T. Zero is the 3D convolution's own padding value
    in the normalised input, so padded frames are exactly what the unpadded model sees past the end."""
    t = frames.shape[2]
    tb = bucket_for(t) if bucket is None else bucket
    assert tb >= t, (t, tb)
    out = np.zeros(frames.shape[:2] + (tb,) + frames.shape[3:], np.float32)
    out[:, :, :t] = frames
    return out, np.array([t], np.int32)


# Power-of-two pre-scales for the encoder LayerNorms whose inputs have large outliers (see
# `_layer_norm`), from `calibrate_ln_scales` on the 38 benchmark sentences plus a random clip. Without
# them, layer 8's LayerNorms see deviations from the mean of ~1000-1400: their squares overflow
# float16 (max 65504). With them, every LayerNorm input has |x - mean| <= 64 and a standard deviation
# <= 4 (sum of squares over 768 channels <= ~12k). In float32 the result is unchanged.
LN_SCALES = {
    "encoders.0.norm_ff_macaron": 8.0, "encoders.0.norm_mha": 8.0, "encoders.0.norm_conv": 8.0,
    "encoders.0.norm_ff": 8.0, "encoders.0.norm_final": 8.0,
    "encoders.6.norm_mha": 2.0,
    "encoders.8.norm_mha": 32.0, "encoders.8.norm_conv": 32.0, "encoders.8.norm_ff": 32.0,
    "encoders.8.norm_final": 32.0,
    "encoders.9.norm_ff": 8.0, "encoders.9.norm_final": 8.0,
    "encoders.10.norm_ff_macaron": 2.0, "encoders.10.norm_mha": 2.0, "encoders.10.norm_conv": 2.0,
    "encoders.10.norm_ff": 2.0, "encoders.10.norm_final": 4.0,
    "encoders.11.norm_ff_macaron": 2.0, "encoders.11.norm_mha": 2.0, "encoders.11.norm_conv": 2.0,
    "encoders.11.norm_ff": 4.0, "encoders.11.norm_final": 16.0,
}


def calibrate_ln_scales(encoder: "EncoderExport", clips) -> "dict[str, float]":
    """Smallest power-of-two scale per encoder LayerNorm such that, over `clips` ((1, 1, T, 88, 88)
    tensors), its input keeps max |x - mean| <= 64 and std <= 4 after dividing by the scale."""
    stats, hooks = {}, []
    names = {m: n for n, m in encoder.named_encoder_norms()}

    def hook(mod, inp):
        x = inp[0]
        d = x - x.mean(-1, keepdim=True)
        s = stats.setdefault(names[mod], [0.0, 0.0])
        s[0] = max(s[0], d.abs().max().item())
        s[1] = max(s[1], d.pow(2).mean(-1).sqrt().max().item())

    for m in names:
        hooks.append(m.register_forward_pre_hook(hook))
    saved, encoder.ln_scales = encoder.ln_scales, {}
    try:
        with torch.inference_mode():
            for x in clips:
                encoder.encode(x)
    finally:
        encoder.ln_scales = saved
        for h in hooks:
            h.remove()
    out = {}
    for n, (dev, std) in stats.items():
        need = max(dev / 64.0, std / 4.0)
        if need > 1:
            out[n] = float(2 ** math.ceil(math.log2(need)))
    return out


def load_reader():
    """The stock model (beam 4, no personal fine-tuning), on the CPU."""
    from lipflow.vsr import LipReader
    return LipReader(device="cpu", beam_size=4, personal=False)


def lm_of(reader) -> nn.Module:
    return reader.beam.full_scorers["lm"]


def _heads(x: torch.Tensor, n_head: int) -> torch.Tensor:
    """(B, L, n_head * D_K) -> (B, n_head, L, D_K)"""
    return x.reshape(x.shape[0], -1, n_head, D_K).transpose(1, 2)


def _self_attend(attn, h, k_past, v_past, mask, n_head):
    """Causal self-attention of the newest position: MultiHeadedAttention.forward_step with an
    explicit cache. h (B, 1, D) normalised layer input; k_past, v_past (B, n_head, P, D_K);
    mask (1, P + 1) additive. Returns the attention output (B, 1, D) and this position's k, v."""
    q = _heads(attn.linear_q(h), n_head)
    k = _heads(attn.linear_k(h), n_head)
    v = _heads(attn.linear_v(h), n_head)
    keys = torch.cat([k_past, k], dim=2)            # (B, n_head, P + 1, D_K): earlier positions, then this one
    values = torch.cat([v_past, v], dim=2)
    scores = torch.matmul(q, keys.transpose(-2, -1)) / math.sqrt(D_K) + mask   # (B, n_head, 1, P + 1)
    x = torch.matmul(torch.softmax(scores, dim=-1), values)                    # (B, n_head, 1, D_K)
    x = x.transpose(1, 2).reshape(h.shape[0], 1, n_head * D_K)
    return attn.linear_out(x), k, v


def _shared_attend(attn, h, mem_k, mem_v):
    """Source attention of B hypotheses against the encoder memory they share
    (MultiHeadedAttention._attend_shared): the B queries are folded into the rows of one product.
    h (B, 1, D); mem_k, mem_v (DEC_HEADS, T, D_K) -> (B, 1, D)"""
    q = attn.linear_q(h).reshape(h.shape[0], DEC_HEADS, D_K).transpose(0, 1)   # (heads, B, D_K)
    scores = torch.matmul(q, mem_k.transpose(-2, -1)) / math.sqrt(D_K)         # (heads, B, T)
    x = torch.matmul(torch.softmax(scores, dim=-1), mem_v)                     # (heads, B, D_K)
    x = x.transpose(0, 1).reshape(h.shape[0], 1, DEC_HEADS * D_K)
    return attn.linear_out(x)


def _log_softmax(x):
    """torch.log_softmax(x, -1) spelled out as (x - max) - log(sum(exp(x - max))), the way torch
    computes it. Core ML would otherwise convert it to log(softmax(x)), which is -inf in float16
    for probabilities below ~6e-8."""
    z = x - torch.amax(x, dim=-1, keepdim=True)
    return z - torch.log(torch.sum(torch.exp(z), dim=-1, keepdim=True))


def _pad_mask(self_mask):
    """(1, P) mask of the cached positions -> (1, P + 1), the newest position appended (always 0)."""
    return torch.cat([self_mask, torch.zeros_like(self_mask[:, :1])], dim=1)


def _layer_norm(norm: nn.LayerNorm, x: torch.Tensor, scale: float) -> torch.Tensor:
    """norm(x), computed as norm(x / scale) with eps / scale^2. For a power of two this is the same
    number in float32 (every intermediate is scaled exactly), but in float16 it keeps the sum of
    squares of a LayerNorm whose input has large outliers from overflowing."""
    if scale == 1:
        return norm(x)
    return F.layer_norm(x * (1.0 / scale), norm.normalized_shape, norm.weight, norm.bias,
                        norm.eps / (scale * scale))


class EncoderExport(nn.Module):
    """frames (1, 1, T, 88, 88), normalised mouth crops -> ctc_logp (1, T, V), mem_kv (12, 12, T, 64).

    The encoder (3D-conv ResNet front end + 12 Conformer blocks) as in `E2E.encoder`, written out
    block by block so each LayerNorm can be pre-scaled (see `_layer_norm`; `ln_scales` maps a
    LayerNorm's module name in the encoder to a power of two, default none). The relative-position
    table is rebuilt for MAX_FRAMES instead of 5000 frames (same values, smaller constant).
    """

    def __init__(self, model, ln_scales: "dict[str, float] | None" = None, max_frames: int = MAX_FRAMES):
        super().__init__()
        from espnet.nets.pytorch_backend.transformer.embedding import RelPositionalEncoding
        enc = model.encoder
        self.frontend = enc.frontend
        self.input_linear = enc.embed[0]
        assert isinstance(enc.embed[1], RelPositionalEncoding)
        self.xscale = enc.embed[1].xscale
        self.register_buffer("rel_pe", RelPositionalEncoding(enc.embed[1].d_model, 0.0, max_frames).pe.clone(),
                             persistent=False)  # (1, 2 * max_frames - 1, D), centre row = relative position 0
        self.centre = max_frames - 1
        self.blocks = enc.encoders
        for b in self.blocks:
            assert b.macaron_style and b.conv_module is not None and b.normalize_before and not b.concat_after
        assert enc.normalize_before
        self.after_norm = enc.after_norm
        self.ctc_lo = model.ctc.ctc_lo
        self.src_kv = nn.ModuleList([m for layer in model.decoder.decoders
                                     for m in (layer.src_attn.linear_k, layer.src_attn.linear_v)])
        self.ln_scales = dict(LN_SCALES if ln_scales is None else ln_scales)
        self._norm_names = {id(m): n for n, m in self.named_encoder_norms()}

    def named_encoder_norms(self):
        """(name, LayerNorm) of the encoder, named as in `E2E.encoder` (e.g. 'encoders.8.norm_mha')."""
        for i, b in enumerate(self.blocks):
            for n in ("norm_ff_macaron", "norm_mha", "norm_conv", "norm_ff", "norm_final"):
                yield f"encoders.{i}.{n}", getattr(b, n)
        yield "after_norm", self.after_norm

    def _ln(self, norm, x):
        return _layer_norm(norm, x, self.ln_scales.get(self._norm_names[id(norm)], 1))

    def encode(self, frames):
        """(1, 1, T, 88, 88) -> (1, T, D): the encoder output (LipReader.encode)."""
        x = self.input_linear(self.frontend(frames)) * self.xscale
        t = x.shape[1]
        pos = self.rel_pe[:, self.centre - t + 1:self.centre + t]   # relative positions t-1 ... -(t-1)
        for b in self.blocks:
            x = x + b.ff_scale * b.feed_forward_macaron(self._ln(b.norm_ff_macaron, x))
            h = self._ln(b.norm_mha, x)
            x = x + b.self_attn(h, h, h, pos, None)
            x = x + b.conv_module(self._ln(b.norm_conv, x))
            x = x + b.ff_scale * b.feed_forward(self._ln(b.norm_ff, x))
            x = self._ln(b.norm_final, x)
        return self._ln(self.after_norm, x)

    def heads(self, enc):
        """Encoder output (1, T, D) -> ctc_logp (1, T, V), mem_kv (12, 12, T, 64)."""
        ctc_logp = _log_softmax(self.ctc_lo(enc))
        mem_kv = torch.stack([_heads(lin(enc), DEC_HEADS)[0] for lin in self.src_kv])
        return ctc_logp, mem_kv

    def forward(self, frames):
        return self.heads(self.encode(frames))


def _rel_attention(attn, h, pos, key_scale, key_bias):
    """RelPositionMultiHeadedAttention.forward(h, h, h, pos, None) with padded keys masked out.

    Scores are (ac + bd) * key_scale + key_bias: for a real key key_scale = 1/sqrt(d_k) = 1/8 and
    key_bias = 0, the same number as ESPnet's (ac + bd) / 8 (a power of two: exact); for a padded key
    key_scale = 0 and key_bias = KEY_PAD, so its score is exactly -1e4, its softmax weight exactly 0,
    and it adds exactly 0 to every query's output. Relative positions only depend on query - key, so
    the bd terms of real pairs are the same whatever the padded length."""
    q, k, v = attn.forward_qkv(h, h, h)                                    # (1, H, Tb, d_k)
    q = q.transpose(1, 2)                                                  # (1, Tb, H, d_k)
    p = attn.linear_pos(pos).view(1, -1, attn.h, attn.d_k).transpose(1, 2)  # (1, H, 2Tb-1, d_k)
    ac = torch.matmul((q + attn.pos_bias_u).transpose(1, 2), k.transpose(-2, -1))
    bd = attn.rel_shift(torch.matmul((q + attn.pos_bias_v).transpose(1, 2), p.transpose(-2, -1)))
    scores = (ac + bd) * key_scale + key_bias                              # (1, H, Tb, Tb)
    x = torch.matmul(torch.softmax(scores, dim=-1), v)                     # (1, H, Tb, d_k)
    return attn.linear_out(x.transpose(1, 2).reshape(1, -1, attn.h * attn.d_k))


def _conv_module(m, x, keep):
    """ConvolutionModule.forward with the depthwise convolution's input zeroed at padded frames:
    exactly the zero padding the unpadded convolution sees past the end. keep (1, 1, Tb)."""
    x = F.glu(m.pointwise_cov1(x.transpose(1, 2)), dim=1) * keep          # (1, D, Tb)
    x = m.activation(m.norm(m.depthwise_conv(x)))
    return m.pointwise_cov2(x).transpose(1, 2)


class BucketedEncoderExport(EncoderExport):
    """frames (1, 1, Tb, 88, 88), length (1,) int32 -> ctc_logp (1, Tb, V), mem_kv (12, 12, Tb, 64).

    The encoder on a clip of `length` frames zero-padded to Tb frames (one of ENCODER_BUCKETS), with
    the padding masked so the first `length` rows of both outputs are EncoderExport's outputs on the
    unpadded clip (up to float summation order). Rows from `length` on are padding: finite, meaningless.

    What mixes frames, and why padding can't leak into real frames:
    - front-end Conv3d (temporal kernel 5, zero padding 2): padded frames are 0.0 in the normalised
      input, the same zeros it pads with. Everything else in the front end (BatchNorm in eval mode,
      Swish, the (1, 3, 3) max-pool, the per-frame 2D ResNet) works frame by frame.
    - Conformer self-attention: padded keys are masked (`_rel_attention`). Relative-position terms
      depend on query - key only.
    - Conformer depthwise Conv1d (kernel 31): its input is zeroed at padded frames (`_conv_module`).
    - Everything else (feed-forwards, LayerNorms, BatchNorm in eval mode, the heads) is per frame.
    Padded frames are never reset: a zero vector would make LayerNorm divide 0 by sqrt(eps) with an
    eps (1e-12) that float16 rounds to 0.
    """

    def __init__(self, model, ln_scales: "dict[str, float] | None" = None, max_frames: int = MAX_FRAMES):
        super().__init__(model, ln_scales, max_frames)
        assert all(b.self_attn.d_k == D_K for b in self.blocks)   # the 1/sqrt(d_k) in the key scale
        self.register_buffer("frame_index", torch.arange(max_frames, dtype=torch.float32), persistent=False)

    def encode_masked(self, frames, length):
        """(1, 1, Tb, 88, 88), (1,) int -> (1, Tb, D)."""
        x = self.input_linear(self.frontend(frames)) * self.xscale
        t = x.shape[1]
        pos = self.rel_pe[:, self.centre - t + 1:self.centre + t]
        valid = (self.frame_index[:t] < length.to(torch.float32)).to(x.dtype)   # (Tb,) 1 real, 0 padding
        keep = valid.reshape(1, 1, t)
        key_scale = (valid * (1.0 / math.sqrt(D_K))).reshape(1, 1, 1, t)
        key_bias = ((valid - 1.0) * -KEY_PAD).reshape(1, 1, 1, t)
        for b in self.blocks:
            x = x + b.ff_scale * b.feed_forward_macaron(self._ln(b.norm_ff_macaron, x))
            x = x + _rel_attention(b.self_attn, self._ln(b.norm_mha, x), pos, key_scale, key_bias)
            x = x + _conv_module(b.conv_module, self._ln(b.norm_conv, x), keep)
            x = x + b.ff_scale * b.feed_forward(self._ln(b.norm_ff, x))
            x = self._ln(b.norm_final, x)
        return self._ln(self.after_norm, x)

    def forward(self, frames, length):
        return self.heads(self.encode_masked(frames, length))


class DecoderStep(nn.Module):
    """One step of the attention decoder for B hypotheses (Decoder.forward_step)."""

    def __init__(self, decoder):
        super().__init__()
        self.embed = decoder.embed[0]                          # nn.Embedding(V, 768)
        pe = decoder.embed[1]                                  # PositionalEncoding
        self.xscale = pe.xscale                                # sqrt(768)
        self.register_buffer("pe", pe.pe[0, :MAX_LEN].clone(), persistent=False)  # (MAX_LEN, 768)
        self.layers = decoder.decoders
        for layer in self.layers:
            assert layer.normalize_before and not layer.concat_after
        assert decoder.normalize_before
        self.after_norm = decoder.after_norm
        self.output_layer = decoder.output_layer

    def forward(self, token, pos, self_kv, self_mask, mem_kv):
        x = self.embed(token.long()) * self.xscale + torch.index_select(self.pe, 0, pos.long())  # (B, 1, 768)
        mask = _pad_mask(self_mask)
        new = []
        for i, layer in enumerate(self.layers):
            att, k, v = _self_attend(layer.self_attn, layer.norm1(x), self_kv[2 * i], self_kv[2 * i + 1],
                                     mask, DEC_HEADS)
            x = x + att
            x = x + _shared_attend(layer.src_attn, layer.norm2(x), mem_kv[2 * i], mem_kv[2 * i + 1])
            x = x + layer.feed_forward(layer.norm3(x))
            new += [k, v]
        y = self.after_norm(x[:, 0])
        return _log_softmax(self.output_layer(y)), torch.stack(new)


class LMStep(nn.Module):
    """One step of the 16-layer Transformer LM for B hypotheses (TransformerLM.batch_score).
    Its input layer: embedding 128 -> linear 512 -> LayerNorm -> ReLU, no position code."""

    def __init__(self, lm):
        super().__init__()
        assert lm.embed_drop is None
        self.embed = lm.embed
        self.input_layer = lm.encoder.embed          # Linear, LayerNorm, Dropout, ReLU, identity
        self.layers = lm.encoder.encoders
        for layer in self.layers:
            assert layer.supports_step and layer.normalize_before and layer.ff_scale == 1.0
        assert lm.encoder.normalize_before
        self.after_norm = lm.encoder.after_norm
        self.output_layer = lm.decoder

    def forward(self, token, self_kv, self_mask):
        x = self.input_layer(self.embed(token.long()))   # (B, 1, 512)
        mask = _pad_mask(self_mask)
        new = []
        for i, layer in enumerate(self.layers):
            att, k, v = _self_attend(layer.self_attn, layer.norm_mha(x), self_kv[2 * i], self_kv[2 * i + 1],
                                     mask, LM_HEADS)
            x = x + att
            x = x + layer.feed_forward(layer.norm_ff(x))
            new += [k, v]
        y = self.after_norm(x[:, 0])
        return _log_softmax(self.output_layer(y)), torch.stack(new)


def build(reader, ln_scales=None):
    """(EncoderExport, DecoderStep, LMStep) in eval mode, sharing the reader's weights."""
    return (EncoderExport(reader.model, ln_scales).eval(), DecoderStep(reader.model.decoder).eval(),
            LMStep(lm_of(reader)).eval())


def frames_of(rois: np.ndarray) -> torch.Tensor:
    """(T, 96, 96) uint8 mouth crops -> (1, 1, T, 88, 88) float32 encoder input (LipReader.to_tensor)."""
    from lipflow.vsr import LipReader
    return LipReader.to_tensor(rois).unsqueeze(0)


class TorchSteps:
    """reference.py step functions backed by the eager PyTorch wrappers (numpy in, numpy out)."""

    def __init__(self, encoder: EncoderExport, decoder: DecoderStep, lm: LMStep,
                 bucketed: "BucketedEncoderExport | None" = None):
        self.encoder, self.decoder, self.lm, self.bucketed = encoder, decoder, lm, bucketed

    @torch.inference_mode()
    def encode(self, frames: np.ndarray):
        """(1, 1, T, 88, 88) -> ctc_logp (T, V), mem_kv (12, 12, T, 64), as numpy."""
        ctc_logp, mem_kv = self.encoder(torch.from_numpy(frames))
        return ctc_logp[0].numpy(), mem_kv.numpy()

    @torch.inference_mode()
    def encode_padded(self, frames: np.ndarray, bucket: "int | None" = None):
        """The same through the bucketed encoder, as the app runs it: padded to `bucket` (default the
        smallest that fits), then cut back to T."""
        t = frames.shape[2]
        x, length = pad_frames(frames, bucket)
        ctc_logp, mem_kv = self.bucketed(torch.from_numpy(x), torch.from_numpy(length))
        return ctc_logp[0, :t].contiguous().numpy(), mem_kv[:, :, :t].contiguous().numpy()

    @torch.inference_mode()
    def heads(self, enc: torch.Tensor):
        """A LipReader encoder output (T, D) -> ctc_logp (T, V), mem_kv (12, 12, T, 64), as numpy."""
        ctc_logp, mem_kv = self.encoder.heads(enc.unsqueeze(0))
        return ctc_logp[0].numpy(), mem_kv.numpy()

    def steps(self, mem_kv: np.ndarray):
        """(decoder, lm) step functions for one utterance, as reference.beam_search takes them."""
        mem = torch.from_numpy(mem_kv)

        @torch.inference_mode()
        def decoder(token, pos, self_kv, self_mask):
            logp, new_kv = self.decoder(torch.from_numpy(token), torch.from_numpy(pos),
                                        torch.from_numpy(self_kv), torch.from_numpy(self_mask), mem)
            return logp.numpy(), new_kv.numpy()

        @torch.inference_mode()
        def lm(token, self_kv, self_mask):
            logp, new_kv = self.lm(torch.from_numpy(token), torch.from_numpy(self_kv), torch.from_numpy(self_mask))
            return logp.numpy(), new_kv.numpy()

        return decoder, lm
