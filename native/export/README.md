# native/export: the Core ML models and the beam-search spec

Python, run once per model release. Turns the PyTorch models into the three Core ML models of the
contract in `native/DESIGN.md`, and holds `reference.py`, the beam search the Swift port follows.

## Contract changes

**The encoder takes fixed lengths** ("buckets", so the Neural Engine can run it; the old flexible
T 8...1500 kept it on the CPU in practice):

- in `frames` (1, 1, Tb, 88, 88), Tb enumerated: 32, 64, 96, 128, 160, 192, 224, 256, 320, 384,
  448, 512, 640, 768, 1024, 1500 (`modules.ENCODER_BUCKETS`, Swift `EncoderBuckets.sizes`; the
  default shape is 128). The clip's T normalised frames, then 0.0 up to the smallest bucket >= T.
- new in `length` (1,) int32 = T. (A (1, Tb) mask input would be a second input with enumerated
  shapes, which coremltools only allows from a macOS 15 / iOS 18 deployment target.)
- out `ctc_logp` (1, Tb, V), `mem_kv` (12, 12, Tb, 64): the first T frames are the clip's, the rest is
  padding; Swift cuts them back to T. The decoder and LM are unchanged (flexible, CPU) and get
  `mem_kv` cut to T.
- `modules.BucketedEncoderExport` masks the padding: padded keys get an attention score of exactly
  -1e4 in every Conformer self-attention (weight exactly 0), and each Conformer depthwise
  convolution's input is zeroed at padded frames (the zero padding it sees past the end of an
  unpadded clip). Nothing else mixes frames: the front-end Conv3d pads with the same zeros a padded
  frame holds, and everything else is per frame (BatchNorm in eval mode). See DESIGN.md.

Clarifications, all followed by `reference.py`:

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
- **Buckets:** steps of 32 frames (1.28 s) up to 256 (10 s), where almost every dictation falls
  (at most 31 padded frames, at most 32% extra work from 4 s up), then +17-33% per step to the
  60 s limit. 16 shapes: few enough to compile, and the 8 common ones are compiled ahead of the
  first dictation by `LipReader.prewarm()`.

Inside the models, invisible to Swift: 22 encoder LayerNorms whose inputs have outliers (up to
~1400 away from the mean) are computed on the input divided by a power of two, so float16 sums of
squares can't overflow (identical in float32); log-softmax is spelled out as
`x - max - log(sum(exp(x - max)))` so float16 never gives -inf; the position tables are not quantized.

## Files

| File | What |
|---|---|
| `modules.py` | PyTorch wrappers with the contract's inputs and outputs, sharing a loaded `LipReader`'s weights: `BucketedEncoderExport` (the exported encoder: padded clip + length), `EncoderExport` (the same unpadded, the reference it is checked against), `DecoderStep`, `LMStep`; the bucket list. |
| `reference.py` | The beam search (numpy) over pluggable step functions, with the CTC prefix scorer. The spec for Swift. |
| `export_coreml.py` | Traces the wrappers, checks each trace against eager at other shapes (and the bucketed encoder against the unpadded one), converts to `.mlpackage` (int8 weights) and writes `tokens.txt`. |
| `check_coreml.py` | macOS: runs `reference.py` on the Core ML models over the 38 benchmark sentences, each clip padded to its bucket as the app does; reports WER, n-best parity and encoder time per bucket; fails if WER is >0.5 points worse. Encoder on `cpu_and_ne` by default, like the app. `--backend torch`: the same on PyTorch (the acceptance test of `reference.py`); add `--pad` for the bucketed encoder. |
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
# ... with the encoder output of the padded, masked encoder (the bucketed path)
uv run python native/export/check_coreml.py --backend torch --pad

# Swift test fixtures
python native/export/fixtures.py native/LipflowKit/Tests/<...>/Fixtures
```

`native/build/` is git-ignored: models and bench data are never committed.

## Results (Linux)

- `reference.py` vs `LipReader.beam_search(enc, nbest=5)`: identical 5-best on 38/38 sentences,
  WER 26.29%.
- **Masked padding** (`BucketedEncoderExport`, float32): the 38 benchmark clips padded to their
  bucket give first-T outputs bitwise equal to the unpadded encoder's. 88 cases (random clips
  T 8...700 and the bench clips in their own and larger buckets up to 1500, tiled clips of
  1100/1499/1500 frames): max |diff| 1.4e-2 in `ctc_logp`, 5.7e-3 in `mem_kv` (on uniform noise
  in a 2x bucket; 9e-5 on real clips), greedy CTC equal everywhere. That is float summation
  order: the same comparisons in float64 differ by at most 3e-12, and the unpadded encoder's own
  float32-vs-float64 error on those inputs is of the same size (8.5e-3 on the worst one).
  `check_coreml.py --backend torch --pad`: 5-best identical to the Python app on 38/38, WER 26.29%.
- **float16 headroom of padded frames:** LayerNorm inputs at padded frames (after the pre-scales)
  are no larger than at real frames (largest std 4.29 vs 4.25, over the bench clips plus noise,
  black and all-zero clips in buckets up to 1500; float16 sums of squares over 768 channels
  overflow at std ~9.2), so padding adds no overflow risk.
- Conversion: every trace matches eager exactly at T 8/33/75/160 (decoder memory), B 1/4/7/16,
  P 1/8/20/511, and the bucketed encoder at buckets 32/64/128/160/256 (padded-vs-unpadded check
  at export, in float64: max |diff| 8e-13, against 13 to 17 with the mask taken out; float32
  is too noisy for it, up to 3.4e-3 on the macOS runner). `LipflowEncoder` 198.8 MB (16
  enumerated shapes), `LipflowDecoder` 59.6 MB, `LipflowLM` 54.7 MB (int8).
- int8 weights simulated in PyTorch (weights read back from the converted packages, the encoder in
  float16): WER 26.29%, top-1 equal on 36/38. Until this branch the encoder's position table
  (2999 x 768) was int8 too, against the intent above: in a float16 model it is the const
  `rel_pe_to_fp16`, which the exclusion by exact op name missed. That was 2.3 MB smaller and
  26.45%, top-1 37/38 (one sentence either way is within the noise: padding alone moves one).
- Smaller weights (per-tensor k-means palettization, the only kind macOS 14 loads), simulated the
  same way on the 38 sentences, encoder / decoder / LM:

  | weights | WER | top-1 equal | total MB | zipped MB |
  |---|---|---|---|---|
  | int8 / int8 / int8 (shipped) | 26.45% | 37/38 | 310.8 | 265.3 |
  | 6 / 6 / 6 bit | 26.13% | 35/38 | 236.2 | 217.6 |
  | 6 / 4 / 4 bit | 25.81% | 22/38 | 208.5 | ~185 |
  | 4 / 4 / 4 bit | 34.84% | 5/38 | 160.3 | 124.0 |

  4-bit breaks the encoder. 6-bit keeps the WER but changes the top guess on 3 of 38 sentences
  (one becomes correct), against a bar of at most 2: not adopted on 38 sentences' evidence. It
  would also add scikit-learn and kmeans1d to the export and take ~8 minutes instead of ~30 s.
- Not run here (needs macOS): Core ML predictions, float16 on the Neural Engine, speed, and
  whether Core ML really places the enumerated-shape encoder on the Neural Engine (the graph still
  has a few shape-derived ops, `shape`/`fill`/`slice_by_index`, which Core ML should fold per
  shape). `check_coreml.py` prints the encoder's compute plan (share of the cost per device) and
  per-bucket times; `lipflow-bench` prints prewarm and encode times per bucket. GitHub's macOS
  runners are VMs, likely without Neural Engine or GPU access: CI probably checks the CPU path only.
