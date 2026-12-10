# native/export: the Core ML models and the beam-search spec

Python, run once per model release. Turns the PyTorch models into the three Core ML models of the
contract in `native/DESIGN.md`, and holds `reference.py`, the beam search the Swift port follows.

## Contract changes

No input, output or shape changes. Clarifications, all followed by `reference.py`:

- **maxlen = min(T, 512)**, not T: positions past 511 don't fit the decoder's position table (P is at
  most 512). Never reached in practice (sentences end after ~10-40 steps).
- **eos always gets its CTC score.** The CTC prefix scorer scores the decoder's top 6 tokens *and*
  eos (`log(r^n + r^b)` of the prefix at the last frame), as ESPnet does; blank is always "log 0"
  (-1e10). Every other token's CTC term is `-1e10 - psi(prefix)`.
- A chosen token outside the 6 scored ones (only eos in practice, which ends the hypothesis) takes
  the CTC state of the last scored column, as ESPnet does.
- **Precision:** the encoder computes in float16 (Neural Engine / GPU); the decoder and LM compute
  in float32 (they run on the CPU). All inputs and outputs are float32 or int32.
- **Minimum OS:** macOS 14 / iOS 17 (Core ML spec 8). Clips must have 8 to 1500 frames.

Inside the models, invisible to Swift: 22 encoder LayerNorms whose inputs have outliers (up to
~1400 away from the mean) are computed on the input divided by a power of two, so float16 sums of
squares can't overflow (identical in float32); log-softmax is spelled out as
`x - max - log(sum(exp(x - max)))` so float16 never gives -inf; the position tables are not quantized.

## Files

| File | What |
|---|---|
| `modules.py` | PyTorch wrappers with the contract's inputs and outputs, sharing a loaded `LipReader`'s weights: `EncoderExport`, `DecoderStep`, `LMStep`. |
| `reference.py` | The beam search (numpy) over pluggable step functions, with the CTC prefix scorer. The spec for Swift. |
| `export_coreml.py` | Traces the wrappers, checks each trace against eager at other shapes, converts to `.mlpackage` (int8 weights) and writes `tokens.txt`. |
| `check_coreml.py` | macOS: runs `reference.py` on the Core ML models over the 38 benchmark sentences, reports WER and n-best parity, fails if WER is >0.5 points worse. `--backend torch`: the same on PyTorch (the acceptance test of `reference.py`). |
| `dump_bench.py` | Writes the benchmark sentences (raw crops) and the Python app's 5-best, for `check_coreml.py` and the Swift end-to-end check. |
| `fixtures.py` | Small JSON fixtures for the Swift unit tests (CTC prefix scores, a toy beam search, tokens to text); format in its docstring. |
| `requirements.txt` | Pinned export venv (torch 2.7.0, coremltools 9.0, numpy 1.26.4). |

## Use

```sh
# models (any OS; ~2 min, ~3 GB RAM)
uv venv -p 3.11 .export-venv && uv pip install -p .export-venv -r native/export/requirements.txt
.export-venv/bin/python native/export/export_coreml.py            # -> native/build/models

# benchmark data and the Python app's answers (the app's env)
uv run python native/export/dump_bench.py native/build/bench

# parity (macOS)
.export-venv/bin/python native/export/check_coreml.py              # --models, --bench, --encoder-units

# reference.py == LipReader.beam_search on the same encoder output (any OS)
uv run python native/export/check_coreml.py --backend torch

# Swift test fixtures
python native/export/fixtures.py native/LipflowKit/Tests/<...>/Fixtures
```

`native/build/` is git-ignored: models and bench data are never committed.

## Results (Linux)

- `reference.py` vs `LipReader.beam_search(enc, nbest=5)`: identical 5-best on 38/38 sentences,
  WER 26.29%.
- Conversion: every trace matches eager exactly at T 8/33/75/160, B 1/4/7/16, P 1/8/20/511.
  `LipflowEncoder` 196.5 MB, `LipflowDecoder` 59.6 MB, `LipflowLM` 54.7 MB (int8).
- int8 weights simulated in PyTorch (and the encoder in float16 too): WER 26.45%, top-1 equal on
  37/38, so `check_coreml.py` should pass.
- Not run here (needs macOS): Core ML predictions, float16 on the Neural Engine, speed. Whether
  Core ML puts a model with a flexible T on the Neural Engine is also unverified; GPU is the fallback.
  GitHub's macOS runners are VMs, likely without Neural Engine or GPU access: CI probably checks
  the CPU path only.
