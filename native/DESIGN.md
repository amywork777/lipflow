# Lipflow for Mac, native (no Python)

Goal: the easiest install, the lightest app and the best out-of-the-box experience. Download a DMG,
drag Lipflow to Applications, open it, grant permissions, and dictate, with no Python, no
terminal and no training step.

The Python app (`lipflow/`) stays the Windows/Linux version and the reference implementation:
every native stage is checked against it.

## Layout

```
native/
  DESIGN.md            this file
  export/              Python, run once per model release (needs the repo's uv env + coremltools)
    modules.py         exportable PyTorch wrappers with explicit inputs/outputs (contract below)
    reference.py       minimal beam search over those wrappers: the spec the Swift port follows
    export_coreml.py   wrappers -> .mlpackage (int8 weights), plus tokens.txt
    check_coreml.py    macOS only: runs the .mlpackages through reference.py, reports parity
  LipflowKit/          Swift package: the engine (macOS 14+, iOS 17+)
    Sources/LipflowKit/
      Core/            pure Swift, builds and tests on Linux: tokens, resampling, alignment,
                       CTC greedy, CTC prefix scoring, beam search, encoder buckets
      Apple/           Core ML models, Vision face tracking, the LipReader facade
                       (#if canImport(CoreML))
    Tests/
  App/                 the menu-bar app (SwiftUI/AppKit), built into Lipflow.app
  scripts/             build-app.sh (bundle, sign, notarize, DMG)
```

## Pipeline (same as the Python app, `lipflow/face.py`, `lipflow/vsr.py`)

1. **Camera:** 30 fps. While recording, each frame keeps a timestamp, a grayscale copy and four
   anchors. The anchors come from Apple Vision face landmarks, replacing MediaPipe: right-eye
   centre, left-eye centre, nose base and mouth centre, in image pixels. The subject's right eye is
   on the image left (unmirrored frame).
   - Late frames wait rather than drop (`alwaysDiscardsLateVideoFrames = false`): a dropped frame
     comes back as a repeat at 25 fps.
   - When Vision is slower than the camera, it runs on every 2nd or 3rd frame only
     (`FaceTrackingThrottle`: moving averages of Vision's time and the rest of a frame's work),
     and a frame that arrives over a frame late skips it until the backlog drains. Untracked
     frames keep their pixels (cropped with the last face box) with nil anchors, which step 3
     interpolates; the clip checks' face ratio counts only tracked frames.
2. **Resample to 25 fps:** `LipReader.resample`, a searchsorted over a grid from t0 in 1/25 s
   steps.
3. **Mouth crops:** `face.mouth_rois`.
   - Interpolate missing anchors, then smooth each over ±6 frames (`m = min(6, i, n-1-i)`) and
     re-centre.
   - Fit a 2D similarity onto `STABLE_REFERENCE`, replicating OpenCV `estimateAffinePartial2D`
     with LMEDS on 4 points:
     1. Try the 13 two-point models that OpenCV's random generator draws (they cover 5 of the 6
        pairs; "all 6 pairs" disagreed with cv2 in ~1% of fits with an outlier). Keep the one with
        the lowest median squared error.
     2. Mark as inliers the points whose squared error is within
        `(2.5 * 1.4826 * (1 + 5/(n-2)) * sqrt(median))^2`.
     3. Refine by least squares (Levenberg-Marquardt) on the inliers.
     4. Fallback for degenerate anchors: least squares, then a plain translation.
     The Swift fit matches cv2 exactly over 20,000 random trials.
   - Warp to 256x256 with OpenCV's fixed-point bilinear sampling (reproduced exactly) and a
     black border.
   - Cut a 96x96 patch centred on the mouth (clamped).
   - Output: uint8.
   - While recording, `IncrementalCrops` keeps the crops that can no longer change
     (`face.final_rois`: 6 settled frames after them, and a face seen 6 or more frames after
     them), so each preview and the final read only compute the new frames. Byte for byte the
     same as `MouthCrops.make` on the whole clip; the 25 fps grid is prefix-stable except a last
     grid time just past the last frame (`Resample.settledCount`).
4. **Tensor:** centre-crop 88x88, `(x/255 - 0.421) / 0.165`, shape (1, 1, T, 88, 88), then
   zero-padded to the encoder's bucket Tb (the smallest of its enumerated lengths >= T).
5. **Encoder (Core ML):** gives CTC log-probabilities and the decoder's cross-attention
   keys/values for the Tb frames, padding masked; Swift keeps the first T.
6. **Live preview:** greedy CTC (collapse repeats, drop blank 0). Paced by `PreviewPacer`:
   starts at least `max(0.45 s, 2 × the last preview's model time)` apart, none after the key is
   released, so the final read rarely queues behind one (never when an encode takes under the
   0.4 s tail).
7. **Final:** joint beam search (below), producing a 5-best list for cleanup.
8. **Cleanup:**
   - Apple Foundation Models where available (macOS 26, Apple Intelligence).
   - Otherwise Claude with the user's own key, stored in Keychain.
   - Otherwise the offline rules (port `cleanup.basic`).

## Model contract (Core ML, produced by `export/export_coreml.py`)

**Vocabulary:** `tokens.txt` holds `<blank>`, then the 5047 units of
`lipflow/unigram5000_units.txt`, then `<eos>`.

- Vocabulary size V = 5049.
- blank = 0, sos = eos = 5048.
- Text: join the tokens after sos up to eos, replace `▁` with a space, collapse whitespace.

**`LipflowEncoder.mlpackage`**: fixed lengths ("buckets"), so the Neural Engine can run it.
- Tb is one of 16 enumerated lengths (`modules.ENCODER_BUCKETS` = Swift `EncoderBuckets.sizes`):
  32, 64, 96, 128, 160, 192, 224, 256, 320, 384, 448, 512, 640, 768, 1024, 1500. Default 128.
  A clip of T frames (8 <= T <= 1500) goes in the smallest bucket >= T.
- in `frames`: float32 (1, 1, Tb, 88, 88): the clip's T normalised frames, then 0.0
- in `length`: int32 (1,), T
- out `ctc_logp`: float32 (1, Tb, V), the log-softmax of the CTC head
- out `mem_kv`: float32 (12, 12, Tb, 64)
  - axis 0 = `2*layer + (0 for K, 1 for V)` over the 6 decoder layers
  - axis 1 = head
  - the decoder's src-attention `linear_k` / `linear_v` of the encoder output, split into heads
- Only the first T rows of `ctc_logp` and the first T along axis 2 of `mem_kv` are the clip's;
  the rest is padding (finite, meaningless). `LipReader.encode` cuts both back to T (one copy
  each), and the decoder gets `mem_kv` (12, 12, T, 64).

**Buckets:** typical dictations are 2-10 s (50-250 frames). Steps of 32 frames (1.28 s) up to 256,
so a clip there pays for at most 31 padded frames (at most 32% extra work from 4 s up); then steps
of +17-33% up to 1024 (at most 33% extra), and 1500, the 60 s limit (46% extra at worst, for a
41 s clip). 16 shapes; the 8 up to 256 cover almost every dictation and every live preview of
one, and are the ones `LipReader.prewarm()` compiles.

**Padding is exact, by construction** (`modules.BucketedEncoderExport`): the model builds
`valid` = (frame index < `length`) and
- masks padded keys in every Conformer self-attention: score `(ac + bd) * valid/8 + (valid - 1) *
  1e4`, which is ESPnet's `(ac + bd) / 8` for real keys and exactly -1e4 (softmax weight exactly 0)
  for padded ones. Relative-position terms depend on query - key only;
- multiplies the input of each Conformer depthwise convolution (kernel 31) by `valid`: the zeros
  the unpadded convolution sees past the end;
- needs nothing else: the front-end Conv3d (temporal kernel 5) pads with zeros, which is what a
  padded frame is in the normalised input, and every other layer (BatchNorm in eval mode,
  feed-forwards, LayerNorms, the ResNet, the heads) works frame by frame.

The real length is an input rather than a (1, Tb) mask because coremltools allows only one input
with enumerated shapes below a macOS 15 / iOS 18 deployment target, and the app supports macOS 14.

Checked in PyTorch (float32, Linux): on all 38 benchmark sentences padded to their bucket the first
T rows are bitwise equal to the unpadded encoder's; padded to larger buckets (up to 1500) they
differ by float summation order only (same computation in float64: <= 3e-12), and `reference.py`
gives the same 5-best on 38/38 (`check_coreml.py --backend torch --pad`).

**`LipflowDecoder.mlpackage`**: one attention-decoder step for B hypotheses that share the
encoder memory. Each hypothesis's query is folded into the rows of one product against
`mem_kv`, as in `MultiHeadedAttention._attend_shared`.
- in `token`: int32 (B, 1), the last token of each hypothesis
- in `pos`: int32 (1,), its position (0 for sos). The decoder adds a sinusoidal position code
  (`embed * sqrt(768) + pe[pos]`).
- in `self_kv`: float32 (12, B, 12, P, 64), self-attention keys/values of earlier positions,
  P >= 1
- in `self_mask`: float32 (1, P)
  - 0 for real positions
  - -1e4 for padding (step 0 passes one padding slot)
- in `mem_kv`: the encoder's, cut to the clip: (12, 12, T, 64), T flexible 8...1500
- out `logp`: float32 (B, V), log-softmax
- out `new_kv`: float32 (12, B, 12, 1, 64), this position's keys/values (append to the cache)

**`LipflowLM.mlpackage`**: one Transformer LM step.
- 16 layers, 8 heads, d_k 64.
- Its input layer is: token embedding 128 → linear 512 → layer norm → ReLU, with no position
  code.
- in `token`: int32 (B, 1)
- in `self_kv`: float32 (32, B, 8, P, 64)
- in `self_mask`: float32 (1, P), as for the decoder
- out `logp`: float32 (B, V)
- out `new_kv`: float32 (32, B, 8, 1, 64)

**Shapes:** the encoder's are enumerated (above); the decoder and LM stay flexible and on the
CPU: B from 1 to 16; P from 1 to 512 (enough for the longest output).

**Weights:** int8 (linear quantization). That is ~310 MB for all three, versus 1.2 GB fp32.

**Compute units:**
- Encoder: `.cpuAndNeuralEngine`. Its enumerated lengths make it eligible for the Neural Engine
  (the old flexible-length model ran on the CPU in practice). GPU stays off: the flexible-length
  model aborted in Apple's MPSGraph compiler with GPU-enabled compute units, and a SIGABRT can't
  be caught. A load or prediction error, including non-finite output in the clip's rows, retries
  with `.cpuOnly` (for every later clip too).
- Each bucket is compiled for the Neural Engine the first time it runs. `LipReader.prewarm()`
  runs one prediction per bucket up to 256 frames on a background queue after `warmup()`, smallest
  first, yielding to real encodes between buckets; encodes and prewarm predictions are serialised.
- Decoder and LM: `.cpuOnly` (tiny batches, many steps). Each beam step runs the two at the same
  time on two threads (`BeamSearch.Config.concurrentScorers`): they read the same tokens and their
  own caches, so the result is identical. On the CI runner nearly all of the beam search's time is
  inside these two predictions (decoder 207 ms, LM 214 ms, the rest 14 ms per sentence, about 10 ms
  per call), so overlapping them is the one large lever left on the CPU side. Measured there: the
  beam search went from 457 to 265 ms per sentence; each call got slightly slower (decoder 9.5 to
  11 ms, LM 10.1 to 10.6 ms) from the two sharing the VM's cores. `lipflow-bench` prints the two
  steps' wall time together as "both".

## Beam search (ESPnet `BatchBeamSearch` as configured in `lipflow/vsr.py`)

**Settings:**
- beam 4
- weights: decoder 0.9, ctc 0.1, lm 0.3, length bonus 0
- pre-beam on the decoder scores, size `int(1.5 * beam)` = 6 (the CTC scores only those tokens)
- maxlen = min(T, 512): the decoder's position table has 512 rows
- `end_detect(M=3, D_end=-10)`, plus stop as soon as the n-best is settled
  (`BeamSearch.settled`, margin 0.01)
- n-best = 5
- eos always gets its CTC score, even outside the pre-beam (as ESPnet does); blank is always -1e10
- exact ties in the top-k: by default the Swift search breaks them the way PyTorch's top-k does,
  which is what ESPnet does; `Config.ties = .lowerIndexFirst` reproduces `reference.py`'s
  ordering. The two differ only on exact ties, which never occur in the fixtures or the real data.

**Each step:**
1. Score every running hypothesis with the decoder and the LM (full vocabulary).
2. Take the top-6 tokens per hypothesis by decoder score.
3. Score those with CTC prefix scoring (`CTCPrefixScoreTH._call_fast`); every other token gets
   -1e10.
4. Weighted sum plus the running score.
5. Global top-`beam` over (hypothesis, token).
6. Move hypotheses ending in eos to `ended`.
7. Gather the K/V caches by previous-hypothesis index and append `new_kv`.

**Start:** a single hypothesis `[sos]` with score 0.

`export/reference.py` must reproduce `LipReader.beam_search(enc, nbest=5)` exactly on the 38
benchmark sentences. The Swift `BeamSearch` must match `reference.py`.

## Vision landmarks (to tune against MediaPipe on the benchmark video)

- **Eyes:** centres of Vision's eye regions, assigned by position in the image rather than by
  Vision's left/right names.
- **Nose base:** the mean of the 3 lowest points of the `nose` region.
- **Mouth:** the average of the outer-lip and inner-lip centres.
- **mouthOpen:** the inner lips' height over the outer lips' width.
- **Grey levels:** the BGRA → grey conversion uses OpenCV's exact 15-bit weights. The 14-bit
  variant is off by one grey level for 0.26% of colours.

## Acceptance

- **Swift core:**
  - Crops match `face.mouth_rois` within ±1 grey level on the same anchors.
  - CTC prefix scores match within 1e-3.
  - The beam search returns `reference.py`'s n-best given the same model outputs.
- **Core ML vs PyTorch** on the 38 benchmark sentences (`check_coreml.py`, macOS CI):
  - WER within 0.5 points of 26.29%.
  - Top-1 identical on most sentences.
- **End to end, Vision landmarks:** WER on the benchmark video within 1 point of the MediaPipe
  pipeline (otherwise tune the anchor mapping).

## Swift API (LipflowKit) used by the app

```swift
public struct Anchors { public var rightEye, leftEye, noseBase, mouth: SIMD2<Double> }  // image px
public struct GrayFrame {            // the face region only, plus its offset in the full frame
    public var width: Int, height: Int, pixels: [UInt8], originX: Int, originY: Int
}
public final class Clip {            // appended to by the camera thread, read by the model thread
    public func append(time: Double, frame: GrayFrame, anchors: Anchors?, mouthOpen: Double, tracked: Bool = true)
    public var duration: Double { get }; public var faceRatio: Double { get }  // faces / tracked frames
    public func snapshot() -> (times: [Double], frames: [GrayFrame], anchors: [Anchors?])
}
public enum MouthCrops { public static func make(times:frames:anchors:) -> [UInt8]? } // T*96*96
public struct IncrementalCrops {     // one per recording: the same bytes as make, new frames only
    public mutating func update(times:frames:anchors:) -> [UInt8]?
}
#if canImport(Vision)
public final class FaceTracker {     // Vision landmarks for one video frame
    public init()
    public func observe(_ pixelBuffer: CVPixelBuffer) -> (anchors: Anchors, mouthOpen: Double, lips: [SIMD2<Double>])?
}
#endif
#if canImport(CoreML)
public final class LipReader {
    public init(models: URL, beam: Int = 4) throws        // folder with the three .mlmodelc + tokens.txt
    public func warmup() throws
    public func prewarm(buckets: [Int] = EncoderBuckets.common,       // background; call after warmup
                        completion: ((Result<[(bucket: Int, milliseconds: Double)], Error>) -> Void)? = nil)
    public func encode(crops: [UInt8], count: Int) throws -> Encoded   // count frames of 96x96; .bucket
    public func preview(_ e: Encoded) -> String                        // greedy CTC, UPPERCASE
    public func read(_ e: Encoded, nbest: Int = 5) throws -> [String]  // beam search, UPPERCASE
}
#endif
```
