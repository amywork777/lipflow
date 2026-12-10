"""Convert modules.py's wrappers to Core ML: LipflowEncoder / LipflowDecoder / LipflowLM .mlpackage
(ML Program, flexible shapes, int8 weights), plus tokens.txt. The contract is native/DESIGN.md.

Usage (repo root, a venv from native/export/requirements.txt; runs on macOS or Linux):
    python native/export/export_coreml.py [--out native/build/models] [--only encoder,decoder,lm]

Each wrapper is traced with torch.jit.trace and the trace is checked against the eager wrapper at
other shapes (the flexible dimensions must not have been frozen) before conversion. Shapes:
T 8...1500 frames, B 1...16 hypotheses, P 1...512 cached positions. Compute precision: float16 for
the encoder (Neural Engine / GPU), float32 for the decoder and LM (they run on the CPU, where
float32 keeps the beam search's scores close to PyTorch's). Weights: int8, per-channel symmetric
linear quantization of every weight with >= 2048 elements.

Core ML predictions need macOS: check_coreml.py runs the beam search on the result there.
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np

os.environ.setdefault("TQDM_DISABLE", "1")   # coremltools' progress bars
import torch  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)

import modules  # noqa: E402

T_MAX, B_MAX = modules.MAX_FRAMES, 16
NAMES = {"encoder": "LipflowEncoder", "decoder": "LipflowDecoder", "lm": "LipflowLM"}


def register_view_as():
    """coremltools has no converter for aten::view_as (used by the Conformer's rel_shift): a reshape
    to the other tensor's runtime shape."""
    from coremltools.converters.mil import Builder as mb
    from coremltools.converters.mil.frontend.torch.ops import _get_inputs
    from coremltools.converters.mil.frontend.torch.torch_op_registry import _TORCH_OPS_REGISTRY, register_torch_op

    if "view_as" in _TORCH_OPS_REGISTRY:
        return

    @register_torch_op
    def view_as(context, node):
        x, other = _get_inputs(context, node, expected=2)
        static = all(isinstance(d, int) for d in other.shape)
        context.add(mb.reshape(x=x, shape=other.shape if static else mb.shape(x=other), name=node.name))


def dir_mb(path: str) -> float:
    return sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(path) for f in fs) / 1e6


def max_diff(a, b) -> float:
    if isinstance(a, (tuple, list)):
        return max(max_diff(x, y) for x, y in zip(a, b))
    return (a - b).abs().max().item()


def trace_checked(module, example, others, tol):
    """Trace module at `example` inputs and check the trace against eager at every input set of
    `others` (different values of the flexible dimensions)."""
    with torch.inference_mode():
        traced = torch.jit.trace(module, example, check_trace=False)
        worst = 0.0
        for ins in [example] + others:
            d = max_diff(module(*ins), traced(*ins))
            worst = max(worst, d)
            shapes = ", ".join("x".join(map(str, t.shape)) for t in ins)
            print(f"  trace vs eager at {shapes}: max |diff| {d:.2e}")
    if not worst <= tol:
        raise SystemExit(f"traced {type(module).__name__} differs from eager by {worst} (> {tol})")
    return traced


def kv_inputs(b, p, layers2, heads, pad=False, seed=0):
    g = torch.Generator().manual_seed(seed)
    kv = torch.randn(layers2, b, heads, p, modules.D_K, generator=g)
    mask = torch.zeros(1, p)
    if pad:
        kv.zero_()
        mask.fill_(modules.MASK_PAD)
    return kv, mask


def tokens(b, seed=0):
    return torch.randint(1, modules.V, (b, 1), generator=torch.Generator().manual_seed(seed), dtype=torch.int32)


def convert(traced, inputs, outputs, precision, quantize, out_path, description, docs):
    import coremltools as ct
    import coremltools.optimize.coreml as cto

    t0 = time.time()
    ml = ct.convert(traced, inputs=inputs, outputs=outputs, convert_to="mlprogram",
                    minimum_deployment_target=ct.target.macOS14,
                    compute_precision=ct.precision.FLOAT16 if precision == "fp16" else ct.precision.FLOAT32)
    print(f"  converted in {time.time() - t0:.0f} s")
    if quantize:
        t0 = time.time()
        cfg = cto.OptimizationConfig(
            global_config=cto.OpLinearQuantizerConfig(
                mode="linear_symmetric", dtype="int8", granularity="per_channel", weight_threshold=2048),
            op_name_configs={"pe": None, "rel_pe": None})   # position tables stay float
        # 12 output channels of one front-end conv are all zero: they get scale 0 (numpy warns about
        # 0/0 while quantizing them) and still dequantize to exactly 0.
        with np.errstate(divide="ignore", invalid="ignore"):
            ml = cto.linear_quantize_weights(ml, cfg)
        print(f"  int8 weights in {time.time() - t0:.0f} s")
    ml.short_description = description
    ml.author = "Lipflow (Auto-AVSR LRS3 weights, non-commercial research licence)"
    ml.user_defined_metadata["contract"] = "native/DESIGN.md"
    ml.user_defined_metadata["precision"] = precision
    ml.user_defined_metadata["weights"] = "int8" if quantize else precision
    for t in inputs:
        ml.input_description[t.name] = docs[t.name]
    for t in outputs:
        ml.output_description[t.name] = docs[t.name]
    ml.save(out_path)
    print(f"  saved {out_path}: {dir_mb(out_path):.1f} MB")
    return dir_mb(out_path)


def export_encoder(enc, args):
    import coremltools as ct
    print("encoder")
    ex = (torch.randn(1, 1, 75, 88, 88, generator=torch.Generator().manual_seed(0)),)
    others = [(torch.randn(1, 1, t, 88, 88, generator=torch.Generator().manual_seed(t)),) for t in (8, 33, 160)]
    traced = trace_checked(enc, ex, others, tol=1e-3)
    T = ct.RangeDim(lower_bound=8, upper_bound=T_MAX, default=75, symbol="T")
    return convert(
        traced, [ct.TensorType(name="frames", shape=(1, 1, T, 88, 88), dtype=np.float32)],
        [ct.TensorType(name="ctc_logp", dtype=np.float32), ct.TensorType(name="mem_kv", dtype=np.float32)],
        args.encoder_precision, args.quantize, os.path.join(args.out, NAMES["encoder"] + ".mlpackage"),
        "Lipflow lip-reading encoder: mouth crops -> CTC log-probabilities and decoder cross-attention keys/values",
        {"frames": "(1, 1, T, 88, 88) mouth crops, centre 88x88 of 96x96, (x/255 - 0.421) / 0.165",
         "ctc_logp": "(1, T, 5049) CTC log-softmax (blank 0, eos 5048)",
         "mem_kv": "(12, 12, T, 64) decoder src-attention keys/values: axis 0 = 2*layer + (0 K, 1 V), axis 1 head"})


def export_decoder(dec, args):
    import coremltools as ct
    print("decoder")
    mem = lambda t, s: torch.randn(12, modules.DEC_HEADS, t, modules.D_K, generator=torch.Generator().manual_seed(s))  # noqa: E731
    pos = lambda p: torch.tensor([p], dtype=torch.int32)  # noqa: E731
    ex = (tokens(4), pos(8), *kv_inputs(4, 8, 12, modules.DEC_HEADS), mem(75, 1))
    others = [(tokens(1, 1), pos(0), *kv_inputs(1, 1, 12, modules.DEC_HEADS, pad=True), mem(8, 2)),
              (tokens(7, 2), pos(20), *kv_inputs(7, 20, 12, modules.DEC_HEADS, seed=3), mem(150, 3)),
              (tokens(16, 3), pos(511), *kv_inputs(16, 511, 12, modules.DEC_HEADS, seed=4), mem(T_MAX, 4))]
    traced = trace_checked(dec, ex, others, tol=1e-3)
    B = ct.RangeDim(lower_bound=1, upper_bound=B_MAX, default=4, symbol="B")
    P = ct.RangeDim(lower_bound=1, upper_bound=modules.MAX_LEN, default=8, symbol="P")
    T = ct.RangeDim(lower_bound=8, upper_bound=T_MAX, default=75, symbol="T")
    return convert(
        traced,
        [ct.TensorType(name="token", shape=(B, 1), dtype=np.int32),
         ct.TensorType(name="pos", shape=(1,), dtype=np.int32),
         ct.TensorType(name="self_kv", shape=(12, B, modules.DEC_HEADS, P, modules.D_K), dtype=np.float32),
         ct.TensorType(name="self_mask", shape=(1, P), dtype=np.float32),
         ct.TensorType(name="mem_kv", shape=(12, modules.DEC_HEADS, T, modules.D_K), dtype=np.float32)],
        [ct.TensorType(name="logp", dtype=np.float32), ct.TensorType(name="new_kv", dtype=np.float32)],
        args.step_precision, args.quantize, os.path.join(args.out, NAMES["decoder"] + ".mlpackage"),
        "Lipflow attention decoder, one step for B hypotheses sharing the encoder memory",
        {"token": "(B, 1) last token of each hypothesis (sos = 5048)",
         "pos": "(1,) position of that token (0 for sos)",
         "self_kv": "(12, B, 12, P, 64) self-attention keys/values of earlier positions (axis 0 = 2*layer + K/V)",
         "self_mask": "(1, P) 0 for real positions, -1e4 for padding (step 0: one padding slot)",
         "mem_kv": "(12, 12, T, 64) the encoder's mem_kv",
         "logp": "(B, 5049) log-softmax of the next token",
         "new_kv": "(12, B, 12, 1, 64) this position's keys/values: append to self_kv"})


def export_lm(lm, args):
    import coremltools as ct
    print("lm")
    ex = (tokens(4), *kv_inputs(4, 8, 32, modules.LM_HEADS))
    others = [(tokens(1, 1), *kv_inputs(1, 1, 32, modules.LM_HEADS, pad=True)),
              (tokens(7, 2), *kv_inputs(7, 20, 32, modules.LM_HEADS, seed=3)),
              (tokens(16, 3), *kv_inputs(16, 511, 32, modules.LM_HEADS, seed=4))]
    traced = trace_checked(lm, ex, others, tol=1e-3)
    B = ct.RangeDim(lower_bound=1, upper_bound=B_MAX, default=4, symbol="B")
    P = ct.RangeDim(lower_bound=1, upper_bound=modules.MAX_LEN, default=8, symbol="P")
    return convert(
        traced,
        [ct.TensorType(name="token", shape=(B, 1), dtype=np.int32),
         ct.TensorType(name="self_kv", shape=(32, B, modules.LM_HEADS, P, modules.D_K), dtype=np.float32),
         ct.TensorType(name="self_mask", shape=(1, P), dtype=np.float32)],
        [ct.TensorType(name="logp", dtype=np.float32), ct.TensorType(name="new_kv", dtype=np.float32)],
        args.step_precision, args.quantize, os.path.join(args.out, NAMES["lm"] + ".mlpackage"),
        "Lipflow subword Transformer language model, one step for B hypotheses",
        {"token": "(B, 1) last token of each hypothesis (sos = 5048)",
         "self_kv": "(32, B, 8, P, 64) self-attention keys/values of earlier positions (axis 0 = 2*layer + K/V)",
         "self_mask": "(1, P) 0 for real positions, -1e4 for padding (step 0: one padding slot)",
         "logp": "(B, 5049) log-softmax of the next token",
         "new_kv": "(32, B, 8, 1, 64) this position's keys/values: append to self_kv"})


def write_tokens(token_list, out):
    assert len(token_list) == modules.V and token_list[0] == "<blank>" and token_list[-1] == "<eos>"
    assert all(t and "\n" not in t for t in token_list)
    path = os.path.join(out, "tokens.txt")
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(token_list) + "\n")
    print(f"tokens.txt: {len(token_list)} tokens")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=os.path.join(ROOT, "native", "build", "models"))
    ap.add_argument("--only", default="encoder,decoder,lm", help="comma-separated subset of encoder,decoder,lm")
    ap.add_argument("--no-quantize", dest="quantize", action="store_false", help="keep float weights")
    ap.add_argument("--encoder-precision", choices=("fp16", "fp32"), default="fp16")
    ap.add_argument("--step-precision", choices=("fp16", "fp32"), default="fp32",
                    help="compute precision of the decoder and LM")
    args = ap.parse_args()
    only = [s for s in args.only.split(",") if s]
    assert all(s in NAMES for s in only), only

    torch.set_grad_enabled(False)
    register_view_as()
    os.makedirs(args.out, exist_ok=True)
    reader = modules.load_reader()
    write_tokens(reader.token_list, args.out)
    enc, dec, lm = modules.build(reader)
    sizes = {}
    if "encoder" in only:
        sizes["encoder"] = export_encoder(enc, args)
    if "decoder" in only:
        sizes["decoder"] = export_decoder(dec, args)
    if "lm" in only:
        sizes["lm"] = export_lm(lm, args)
    import resource
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1e9 if sys.platform == "darwin" else 1e6)
    print("\n" + ", ".join(f"{NAMES[k]} {v:.1f} MB" for k, v in sizes.items()) +
          f" (total {sum(sizes.values()):.1f} MB) in {args.out}; peak memory {peak:.1f} GB")


if __name__ == "__main__":
    main()
