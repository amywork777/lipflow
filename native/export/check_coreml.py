"""Run reference.py's beam search on the exported models over the 38 benchmark sentences and compare
with the Python app (macOS: Core ML predictions need macOS).

Usage (repo root):
    python native/export/dump_bench.py native/build/bench        # once, in the app's env
    python native/export/check_coreml.py [--models native/build/models] [--bench native/build/bench]

Each clip goes through the encoder the way the app sends it: zero-padded to the smallest of the
model's enumerated lengths (its buckets) that holds it, with its real length, and the outputs cut back
to that length. Prints, per sentence and in total: WER against the reference transcripts, how many
top-1 / whole 5-best lists equal the PyTorch app's (`nbest` in bench.json, from
LipReader.beam_search), and the encoder time per bucket. Exits 1 if the WER is more than 0.5 points
worse than the PyTorch app's on the same sentences (26.29% on the stock benchmark).

`--backend torch` runs the same search with the eager PyTorch wrappers (modules.py) on
LipReader.encode's output instead, and also compares with LipReader.beam_search run live on that
same encoder output: the acceptance test of reference.py (any 5-best difference exits 1). With
`--pad`, the encoder output comes from modules.BucketedEncoderExport on the clip padded to its bucket
instead (still compared with LipReader.beam_search on the unpadded clip): the proof that masked
padding doesn't change the n-best. Needs the app's env, works on any OS.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)

import reference  # noqa: E402

EXPECTED_WER = 0.2629   # LipReader, beam 4, 5-best top-1, stock models
TOLERANCE = 0.005       # 0.5 points
_MEAN, _STD = 0.421, 0.165


def words(text: str) -> "list[str]":
    return re.findall(r"[a-z0-9']+", text.lower())   # as lipflow.personal.words_of


def word_errors(hyp: str, ref: str) -> "tuple[int, int]":
    """(edit distance in words, reference length), as lipflow.bench.wer."""
    h, r = words(hyp), words(ref)
    d = list(range(len(r) + 1))
    for i, a in enumerate(h, 1):
        prev, d[0] = d[0], i
        for j, b in enumerate(r, 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (a != b))
    return d[-1], len(r)


def load_bench(folder: str) -> "list[dict]":
    with open(os.path.join(folder, "bench.json"), encoding="utf-8") as f:
        items = json.load(f)
    for it in items:
        it["rois"] = np.fromfile(os.path.join(folder, it["file"]), np.uint8).reshape(it["frames"], 96, 96)
    return items


def frames_of(rois: np.ndarray) -> np.ndarray:
    """(T, 96, 96) uint8 -> (1, 1, T, 88, 88) float32: centre 88x88, (x/255 - 0.421) / 0.165."""
    x = rois.astype(np.float32) / np.float32(255.0)
    o = (rois.shape[-1] - 88) // 2
    x = x[:, o:o + 88, o:o + 88]
    return ((x - np.float32(_MEAN)) / np.float32(_STD))[None, None].astype(np.float32)


def pad_to(frames: np.ndarray, bucket: int) -> np.ndarray:
    """(1, 1, T, 88, 88) -> (1, 1, bucket, 88, 88), zero frames after T (modules.pad_frames)."""
    out = np.zeros(frames.shape[:2] + (bucket,) + frames.shape[3:], np.float32)
    out[:, :, :frames.shape[2]] = frames
    return out


def compute_plan_summary(path: str, units):
    """Where Core ML plans to run the encoder's operations (MLComputePlan, macOS 14.4+): the share of
    its estimated cost per preferred device. Diagnostic only; prints why when it can't tell."""
    try:
        import collections
        import coremltools as ct
        from coremltools.models.compute_plan import MLComputePlan
        plan = MLComputePlan.load_from_path(ct.utils.compile_model(path), compute_units=units)
        cost, count = collections.Counter(), collections.Counter()
        for op in plan.model_structure.program.functions["main"].block.operations:
            usage = plan.get_compute_device_usage_for_mlprogram_operation(op)
            if usage is None:
                continue
            device = type(usage.preferred_compute_device).__name__.replace("ML", "").replace("ComputeDevice", "")
            c = plan.get_estimated_cost_for_mlprogram_operation(op)
            cost[device] += c.weight if c is not None else 0.0
            count[device] += 1
        print("encoder compute plan: " + ", ".join(f"{d} {count[d]} ops ({cost[d]:.0%} of the cost)"
                                                  for d, _ in cost.most_common()))
    except Exception as e:  # noqa: BLE001
        print(f"(no encoder compute plan: {e})")


class CoreMLSteps:
    """reference.py step functions backed by the three .mlpackages."""

    UNITS = {"all": "ALL", "cpu_and_gpu": "CPU_AND_GPU", "cpu_only": "CPU_ONLY", "cpu_and_ne": "CPU_AND_NE"}

    def __init__(self, models: str, encoder_units: str = "cpu_and_ne"):
        import coremltools as ct
        cu = getattr(ct.ComputeUnit, self.UNITS[encoder_units])
        t0 = time.perf_counter()
        self.enc = ct.models.MLModel(os.path.join(models, "LipflowEncoder.mlpackage"), compute_units=cu)
        self.dec = ct.models.MLModel(os.path.join(models, "LipflowDecoder.mlpackage"),
                                     compute_units=ct.ComputeUnit.CPU_ONLY)
        self.lm = ct.models.MLModel(os.path.join(models, "LipflowLM.mlpackage"), compute_units=ct.ComputeUnit.CPU_ONLY)
        print(f"loaded the Core ML models in {time.perf_counter() - t0:.1f} s (encoder on {encoder_units})")
        # The encoder's enumerated input lengths, read from the model itself
        frames = next(i for i in self.enc.get_spec().description.input if i.name == "frames")
        self.buckets = sorted(int(s.shape[2]) for s in frames.type.multiArrayType.enumeratedShapes.shapes)
        if not self.buckets:
            raise SystemExit("LipflowEncoder has no enumerated input lengths: re-export it (export_coreml.py)")
        print(f"encoder buckets: {', '.join(map(str, self.buckets))}")
        self.bucket_times: "dict[int, list[float]]" = {}
        compute_plan_summary(os.path.join(models, "LipflowEncoder.mlpackage"), cu)

    def encode(self, frames: np.ndarray):
        """(1, 1, T, 88, 88) -> ctc_logp (T, V), mem_kv (12, 12, T, 64): padded to the smallest bucket
        >= T, with length T, and cut back to T (what LipReader.encode does in Swift)."""
        t = frames.shape[2]
        bucket = next(b for b in self.buckets if b >= t)
        t0 = time.perf_counter()
        out = self.enc.predict({"frames": pad_to(frames, bucket), "length": np.array([t], np.int32)})
        self.bucket_times.setdefault(bucket, []).append(time.perf_counter() - t0)
        ctc_logp = np.asarray(out["ctc_logp"], np.float32)
        mem_kv = np.asarray(out["mem_kv"], np.float32)
        assert ctc_logp.shape[1] == bucket and mem_kv.shape[2] == bucket, (ctc_logp.shape, mem_kv.shape, bucket)
        return np.ascontiguousarray(ctc_logp[0, :t]), np.ascontiguousarray(mem_kv[:, :, :t])

    def steps(self, mem_kv: np.ndarray):
        def decoder(token, pos, self_kv, self_mask):
            o = self.dec.predict({"token": token, "pos": pos, "self_kv": self_kv, "self_mask": self_mask,
                                  "mem_kv": mem_kv})
            return np.asarray(o["logp"], np.float32), np.asarray(o["new_kv"], np.float32)

        def lm(token, self_kv, self_mask):
            o = self.lm.predict({"token": token, "self_kv": self_kv, "self_mask": self_mask})
            return np.asarray(o["logp"], np.float32), np.asarray(o["new_kv"], np.float32)

        return decoder, lm


def diagnose(backend: CoreMLSteps, items, n: int):
    """Where Core ML and PyTorch part ways, on the first n sentences (needs torch and the repo)."""
    try:
        import modules
    except Exception as e:  # noqa: BLE001
        print(f"(no diagnosis: {e})")
        return
    reader = modules.load_reader()
    enc_m, dec_m, lm_m = modules.build(reader)
    ts = modules.TorchSteps(enc_m, dec_m, lm_m)
    for it in items[:n]:
        frames = frames_of(it["rois"])
        c_logp, c_mem = backend.encode(frames)
        t_logp, t_mem = ts.encode(frames)
        print(f"  {it['file']}: ctc_logp max|diff| {np.abs(c_logp - t_logp).max():.4f}, "
              f"mem_kv max|diff| {np.abs(c_mem - t_mem).max():.4f} (max|mem_kv| {np.abs(t_mem).max():.1f}), "
              f"greedy CTC equal: {np.array_equal(c_logp.argmax(-1), t_logp.argmax(-1))}")
        cd, cl = backend.steps(t_mem)
        td, tl = ts.steps(t_mem)
        tok = np.full((1, 1), t_logp.shape[1] - 1, np.int32)
        kv = np.zeros((12, 1, 12, 1, 64), np.float32)
        mask = np.full((1, 1), reference.MASK_PAD, np.float32)
        a, b = cd(tok, np.zeros(1, np.int32), kv, mask)[0], td(tok, np.zeros(1, np.int32), kv, mask)[0]
        lkv = np.zeros((32, 1, 8, 1, 64), np.float32)
        c, d = cl(tok, lkv, mask)[0], tl(tok, lkv, mask)[0]
        print(f"    first step: decoder logp max|diff| {np.abs(a - b).max():.4f}, LM logp max|diff| {np.abs(c - d).max():.4f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", default=os.path.join(ROOT, "native", "build", "models"))
    ap.add_argument("--bench", default=os.path.join(ROOT, "native", "build", "bench"),
                    help="folder written by dump_bench.py")
    ap.add_argument("--backend", choices=("coreml", "torch"), default="coreml")
    ap.add_argument("--encoder-units", choices=tuple(CoreMLSteps.UNITS), default="cpu_and_ne",
                    help="the app's default is cpu_and_ne (Neural Engine where Core ML can, else CPU)")
    ap.add_argument("--pad", action="store_true",
                    help="--backend torch: encode with the bucketed (padded, masked) PyTorch encoder")
    ap.add_argument("--limit", type=int, default=0, help="only the first N sentences")
    args = ap.parse_args()

    items = load_bench(args.bench)
    if args.limit:
        items = items[:args.limit]
    tokens = reference.read_tokens(os.path.join(args.models, "tokens.txt")) if args.backend == "coreml" else None

    reader = None
    if args.backend == "torch":
        import modules
        reader = modules.load_reader()
        tokens = reader.token_list
        backend = modules.TorchSteps(*modules.build(reader),
                                     bucketed=modules.BucketedEncoderExport(reader.model).eval() if args.pad else None)
    else:
        backend = CoreMLSteps(args.models, args.encoder_units)

    errs = ref_errs = n = top1 = five = live = 0
    t_enc = t_beam = 0.0
    for k, it in enumerate(items, 1):
        t = time.perf_counter()
        if reader is not None:
            enc = reader.encode(it["rois"])           # LipReader's own encoder output
            if args.pad:                              # the padded clip through the masked encoder
                ctc_logp, mem_kv = backend.encode_padded(modules.frames_of(it["rois"]).numpy())
            else:
                ctc_logp, mem_kv = backend.heads(enc)
        else:
            ctc_logp, mem_kv = backend.encode(frames_of(it["rois"]))
        t_enc += time.perf_counter() - t
        t = time.perf_counter()
        decoder, lm = backend.steps(mem_kv)
        res = reference.beam_search(ctc_logp, decoder, lm, nbest=5)
        got = reference.texts(res.hyps[:5], tokens)
        t_beam += time.perf_counter() - t

        want = it["nbest"]
        if reader is not None:                        # the acceptance test: same encoder output
            want = reader.beam_search(enc, nbest=5)
            live += got == want
        e, m = word_errors(got[0] if got else "", it["text"])
        re_, _ = word_errors(it["nbest"][0], it["text"])
        errs, ref_errs, n = errs + e, ref_errs + re_, n + m
        top1 += bool(got) and got[0] == want[0]
        five += got == want
        flag = "" if got == want else ("   [5-best differs]" if got[:1] == want[:1] else "   [TOP-1 DIFFERS]")
        print(f"[{k}/{len(items)}] {e}/{m} wrong, {res.steps} steps  {got[0] if got else ''}{flag}", flush=True)
        if got != want:
            print(f"      got  {got}\n      want {want}")

    wer, ref_wer = errs / max(n, 1), ref_errs / max(n, 1)
    print(f"\n{len(items)} sentences, backend {args.backend}")
    print(f"  WER {wer:.2%}  (PyTorch app on the same sentences: {ref_wer:.2%}; stock benchmark {EXPECTED_WER:.2%})")
    print(f"  top-1 equal to the PyTorch app: {top1}/{len(items)}, whole 5-best equal: {five}/{len(items)}")
    print(f"  encoder {t_enc:.1f} s, beam search {t_beam:.1f} s")
    for b, ts in sorted(getattr(backend, "bucket_times", {}).items()):
        print(f"    bucket {b:4d}: {len(ts):2d} clips, encoder {1000 * np.mean(ts):.0f} ms mean "
              f"(first {1000 * ts[0]:.0f} ms)")
    ok = wer <= ref_wer + TOLERANCE
    if reader is not None:
        print(f"  reference.py == LipReader.beam_search on the same encoder output: {live}/{len(items)}")
        ok = ok and live == len(items)
    elif not ok:
        print("WER check failed; comparing with PyTorch:")
        diagnose(backend, items, 2)
    print("OK" if ok else "FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
