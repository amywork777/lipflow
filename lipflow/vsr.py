"""Visual speech recognition: mouth crops -> text.

Wraps the Auto-AVSR LRS3 visual-only model (Ma et al., 2023; Apache 2.0) and its
subword Transformer language model, decoded with ESPnet's batch beam search.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import platform
import sys
import time

import numpy as np
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from . import langpack  # noqa: E402
from espnet.asr.asr_utils import add_results_to_json, get_model_conf  # noqa: E402
from espnet.nets.batch_beam_search import BatchBeamSearch  # noqa: E402
from espnet.nets.lm_interface import dynamic_import_lm  # noqa: E402
from espnet.nets.pytorch_backend.e2e_asr_transformer import E2E  # noqa: E402
from espnet.nets.scorers.length_bonus import LengthBonus  # noqa: E402

MODEL_FPS = 25
PERSONAL_LM_WEIGHT = 0.2
MODELS = os.path.join(ROOT, "models")
_MEAN, _STD = 0.421, 0.165


@contextlib.contextmanager
def _skip_init():
    """Build modules without random initialisation, when every weight is loaded right after:
    filling 240M parameters with random numbers took most of the model's construction time."""
    names = ("uniform_", "normal_", "kaiming_uniform_", "kaiming_normal_", "xavier_uniform_",
             "xavier_normal_", "trunc_normal_")
    saved = {n: getattr(torch.nn.init, n) for n in names}
    for n in names:
        setattr(torch.nn.init, n, lambda tensor, *a, **k: tensor)
    try:
        yield
    finally:
        for n, f in saved.items():
            setattr(torch.nn.init, n, f)


def _load_weights(module: torch.nn.Module, path: str):
    """Load a state dict into a module built under _skip_init (strict: every weight must be there).

    Copied into the module's own tensors rather than memory-mapped and assigned: either of those
    keeps the checkpoint's memory instead of freeing it, and glibc then hands every encode fresh
    pages (~1M page faults per 20 clips, 10-15% slower encoding) instead of reusing freed heap."""
    module.load_state_dict(langpack.unwrap_checkpoint(torch.load(path, map_location="cpu", weights_only=True)))


def apple_gpu() -> bool:
    """MPS on Apple Silicon. Intel Macs report MPS too (AMD GPUs), but it's unreliable there."""
    return torch.backends.mps.is_available() and platform.machine() == "arm64"


def pick_encoder_device(pref: str = "auto") -> torch.device:
    if pref != "auto":
        return torch.device(pref)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if apple_gpu():
        return torch.device("mps")
    return torch.device("cpu")


class LipReader:
    def __init__(self, device: str = "auto", beam_size: int = 20, lm_weight: "float | None" = None,
                 ctc_weight: "float | None" = None, use_lm: bool = True, personal_weight: "float | None" = None,
                 personal: bool = True, lang: "str | None" = None):
        # Which language's models to load (see langpack.py); None means --lang / LIPFLOW_LANG / English.
        self.pack = langpack.load(lang)
        self.lang = self.pack.code
        lm_weight = self.pack.decode.get("lm_weight", 0.3) if lm_weight is None else lm_weight
        ctc_weight = self.pack.decode.get("ctc_weight", 0.1) if ctc_weight is None else ctc_weight
        # The face and phrasing models you train are copies of the English models: never load them
        # on top of another language's weights.
        personal = personal and self.pack.personal
        # The 3D-conv + conformer encoder is 17x faster on the Apple GPU; beam search is
        # thousands of tiny ops and runs faster on CPU, so the two are split.
        self.enc_device = pick_encoder_device(device)
        self.device = torch.device("cuda") if self.enc_device.type == "cuda" else torch.device("cpu")
        missing = self.pack.missing_files()
        if missing:
            raise FileNotFoundError(
                f"Missing model files for language '{self.lang}':\n  " + "\n  ".join(missing)
                + ("\nRun the setup script (setup.sh / setup.ps1) to download them." if self.pack.is_english else ""))
        with open(self.pack.vsr_conf, "rb") as f:
            confs = json.load(f)
        conf = confs if isinstance(confs, dict) else confs[2]
        args = argparse.Namespace(**conf)
        self.token_list = self.pack.token_list(conf)
        odim = len(self.token_list)

        with _skip_init():
            self.model = E2E(odim, args)
        _load_weights(self.model, self.pack.vsr_weights)
        # Your face: a fine-tuned copy of the visual model from onboarding (only the changed tensors)
        self.personal_vsr = False
        from .paths import PERSONAL_LM, PERSONAL_VSR
        pv = PERSONAL_VSR
        if personal and os.path.exists(pv):
            self.model.load_state_dict(torch.load(pv, map_location="cpu", weights_only=True), strict=False)
            self.personal_vsr = True
        self.model.to(self.device).eval()
        self.model.encoder.to(self.enc_device)

        scorers = self.model.scorers()
        lm = None
        if use_lm and lm_weight > 0 and os.path.exists(self.pack.lm_weights):
            lm_path = self.pack.lm_weights
            lm_args = get_model_conf(lm_path, self.pack.lm_conf)
            lm_class = dynamic_import_lm(getattr(lm_args, "model_module", "default"), lm_args.backend)
            with _skip_init():
                lm = lm_class(odim, lm_args)
            _load_weights(lm, lm_path)
            lm.eval()
        scorers["lm"] = lm
        # How you talk: a copy of the LM fine-tuned on your phrases (lipflow train-lm), scored
        # alongside the general one so the search still knows ordinary English.
        plm = None
        pl = PERSONAL_LM
        if lm is not None and personal and os.path.exists(pl):
            with _skip_init():
                plm = lm_class(odim, lm_args)
            _load_weights(plm, pl)
            plm.eval()
        self.personal_lm = plm is not None
        pw = PERSONAL_LM_WEIGHT if personal_weight is None else personal_weight
        if plm is not None and pw > 0:
            scorers["plm"] = plm
        scorers["length_bonus"] = LengthBonus(odim)
        self.beam = BatchBeamSearch(
            beam_size=beam_size,
            vocab_size=odim,
            weights=dict(decoder=1.0 - ctc_weight, ctc=ctc_weight, lm=lm_weight if lm else 0.0, length_bonus=0.0,
                         **({"plm": pw} if "plm" in scorers else {})),
            scorers=scorers,
            sos=odim - 1,
            eos=odim - 1,
            token_list=self.token_list,
            pre_beam_score_key="decoder",
        ).to(self.device).eval()

    @staticmethod
    def resample(timestamps: list[float], n_frames: int) -> list[int]:
        """Indices that turn a variable-rate capture into a steady 25 fps sequence."""
        if n_frames == 0:
            return []
        t = np.asarray(timestamps, dtype=np.float64)
        grid = np.arange(t[0], t[-1] + 1e-9, 1.0 / MODEL_FPS)
        return np.clip(np.searchsorted(t, grid), 0, n_frames - 1).tolist()

    @staticmethod
    def to_tensor(rois: np.ndarray) -> torch.Tensor:
        """(T, 96, 96) uint8 -> (C=1, T, 88, 88) normalised; encode() adds the batch dim."""
        x = torch.from_numpy(rois).float() / 255.0
        o = (x.shape[-1] - 88) // 2
        x = x[:, o:o + 88, o:o + 88]
        return ((x - _MEAN) / _STD).unsqueeze(0)

    @torch.inference_mode()
    def encode(self, rois: np.ndarray) -> torch.Tensor:
        # Tried and measured on the benchmark, no gain: averaging with the mirrored clip (36.3% ->
        # 37.4% WER), beam 20, CTC weight 0.2/0.3, LM weight 0.2-0.6. Stock decoding stays.
        return self.backend(self.frontend(rois))

    @torch.inference_mode()
    def frontend(self, rois: np.ndarray) -> torch.Tensor:
        """(T, 96, 96) uint8 mouth crops -> (T, 512) visual features: the 3D conv + ResNet front end,
        where each output frame only sees FRONTEND_CONTEXT input frames either side of it."""
        x = self.to_tensor(rois).unsqueeze(0).to(self.enc_device)
        return self.model.encoder.frontend(x)[0]

    @torch.inference_mode()
    def backend(self, feats: torch.Tensor) -> torch.Tensor:
        """(T, 512) front-end features -> (T, adim) encoder output: the Conformer (sees the whole clip)."""
        enc = self.model.encoder
        xs = enc.embed(feats.unsqueeze(0))
        xs, _ = enc.encoders(xs, None)
        if isinstance(xs, tuple):
            xs = xs[0]
        if enc.normalize_before:
            xs = enc.after_norm(xs)
        return xs.squeeze(0).to(self.device)

    @torch.inference_mode()
    def greedy(self, enc: torch.Tensor) -> str:
        """CTC best path: ~1 ms, used for the live preview while you are still talking."""
        ids = self.model.ctc.argmax(enc.unsqueeze(0))[0].tolist()
        out, prev = [], None
        for i in ids:
            if i != prev and i != 0:
                out.append(self.token_list[i])
            prev = i
        return self._clean("".join(out))

    @torch.inference_mode()
    def beam_search(self, enc: torch.Tensor, nbest: int = 1) -> "str | list[str]":
        for module in self.beam.full_scorers["decoder"].modules():
            if hasattr(module, "_mem_kv"):
                del module._mem_kv
        # Stop once the n-best we return can't change any more (exact, see BeamSearch.settled)
        hyps = self.beam(enc, nbest=max(nbest, 1))
        texts = []
        for h in hyps[:max(nbest, 1)]:
            t = self._clean(add_results_to_json([h.asdict()], self.token_list))
            if t not in texts:
                texts.append(t)
        return texts if nbest > 1 else texts[0]

    @staticmethod
    def _clean(text: str) -> str:
        # "▁" marks a word start in subword models, "<space>" in character models
        return " ".join(text.replace("▁", " ").replace("<space>", " ").replace("<eos>", "").split())

    def read(self, rois: np.ndarray, fast: bool = False) -> tuple[str, float]:
        """Return (UPPERCASE transcript, seconds spent)."""
        t0 = time.time()
        enc = self.encode(rois)
        text = self.greedy(enc) if fast else self.beam_search(enc)
        return text, time.time() - t0

    def warmup(self):
        self.read(np.zeros((25, 96, 96), dtype=np.uint8))


FRONTEND_CONTEXT = 2  # the front end's 3D conv spans 5 frames: 2 either side


class ClipEncoder:
    """Encodes a recording while it is still growing, without redoing earlier work.

    The live preview re-reads the whole clip every PREVIEW_EVERY seconds. Most of that work only
    looks at a few frames around each frame: the mouth crop (landmarks smoothed over ±6 frames)
    and the 3D-conv + ResNet front end (±2 frames, over half of the encoder on a CPU). For all but the
    last few frames those results are final, so they are kept and only new frames are computed.
    When you let go, what's left is the last ~20 frames and the Conformer, which sees the whole
    clip. The result is the same as encoding the finished clip in one go.
    """

    def __init__(self, reader: LipReader):
        self.reader = reader
        self.rois = np.zeros((0, 96, 96), np.uint8)  # final mouth crops, frames [0, len)
        self.feats: "torch.Tensor | None" = None     # final front-end features, frames [0, len)

    def update(self, ts: list, grays: list, anchors: list) -> "tuple[np.ndarray, torch.Tensor] | tuple[None, None]":
        """Mouth crops (T, 96, 96) and encoder output (T, adim) of the clip so far (resampled to 25
        fps), or (None, None) if no face was found in it."""
        from .face import final_rois, mouth_rois
        idx = LipReader.resample(ts, len(ts))
        frames, anc = [grays[i] for i in idx], [anchors[i] for i in idx]
        done = len(self.rois)
        tail = mouth_rois(frames, anc, start=done)
        if tail is None:
            return None, None
        rois = np.concatenate([self.rois, tail]) if done else tail
        n_final = final_rois(len(frames), anc)
        if n_final > done:
            self.rois = rois[:n_final].copy()

        with torch.inference_mode():
            nf = 0 if self.feats is None else len(self.feats)
            lo = max(nf - FRONTEND_CONTEXT, 0)  # recompute from a little before, for context
            new = self.reader.frontend(rois[lo:])[nf - lo:]
            feats = new if self.feats is None else torch.cat([self.feats, new])
            final = len(self.rois) - FRONTEND_CONTEXT  # needs the final crops on both sides
            if final > nf:
                self.feats = feats[:final].clone()
            return rois, self.reader.backend(feats)
