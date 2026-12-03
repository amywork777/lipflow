# Lipflow iOS evaluation — 2026-12-03

Provisional recommendation: retain int8 weights, greedy CTC, aligned 96px ROI → centered 88px input at 25 fps, and manual capture. Do not enable motion auto-capture by default. This is a smoke evaluation, not evidence of the best setup on held-out silent speech.

Host: Apple M4 Max, 36 GB memory; coremltools 9.0. One bundled 192-frame public sample, previously used for parity, was evaluated. No independent held-out corpus was supplied; training overlap is unknown. WER below is raw word edit distance (including number wording), not held-out WER. Warm inference: one warm-up, three timed predictions; median reported. Runs shared this Mac with conversion work, so timings are indicative and confounded by contention. CPU_AND_NE allows CPU fallback and does not establish Neural Engine residency. No new simulator or physical iPhone timing was measured.

| Model | Package MiB | CPU median s | CPU+NE policy median s | Sample WER (CPU) |
|---|---:|---:|---:|---:|
| int8 | 185.7 | 0.562 | 0.626 | 35% |
| FP16 | 369.6 | 0.481 | 0.549 | 30% |
| palette4 | 93.2 | 0.369 | 0.427 | 30% |

| int8 input fps | 88px crop offset within 96px ROI | CPU median s | Sample WER |
|---|---:|---:|---:|
| 25 | 0 | 0.489 | 30% |
| 25 | 4 | 0.562 | 35% |
| 25 | 8 | 0.421 | 25% |
| 20 | 0 | 0.432 | 50% |
| 20 | 4 | 0.366 | 50% |
| 20 | 8 | 0.595 | 50% |
| 15 | 0 | 0.379 | 60% |
| 15 | 4 | 0.275 | 40% |
| 15 | 8 | 0.445 | 45% |

Offsets 0/4/8 move both crop axes; these test misalignment sensitivity, not different model spatial dimensions. Lower fps drops frames without retraining and changes temporal scale. Keep the trained center/25 fps pipeline pending independent validation.

| Decoder (PyTorch CPU, same encoder output) | Decode seconds | Sample WER |
|---|---:|---:|
| greedy | 0.011 | 30% |
| ctc_beam_lm | 15.434 | 20% |

Beam width 20, CTC weight 1, LM weight 0.3, no attention decoder or pre-beam pruning. Single decode timing, not warmed repeated latency. The supplied Transformer LM adds ~205 MiB on disk and is not yet exported to Core ML/iOS. Its sample improvement does not justify its latency/storage for the default prototype.

AirPods feasibility: `ios/Experiments/HeadphoneTrigger.swift` is a standalone, opt-in callback prototype, not wired into the app. Swift type-check passed. It observes user acceleration, calibrates a resting floor for two seconds, requires 0.2 s sustained motion, stops after 0.8 s quiet or ten seconds, and reports timestamp-derived Hz. Errors/gaps stop updates. The host must connect callbacks to capture, include NSMotionUsageDescription, handle foreground lifecycle and obtain camera permission. Thresholds are hypotheses; head turns, walking and chewing can trigger it.

Apple documents availability checks, motion callbacks, and the required privacy key, but gives no guaranteed headphone sampling frequency or configurable headphone update interval. Do not apply CMMotionManager rate guarantees to CMHeadphoneMotionManager. If actual delivery is 25 Hz, Nyquist is 12.5 Hz: potentially enough for gross motion envelopes, not audio-frequency jaw vibration; that is a conditional estimate, not a measurement. Only real AirPods + iPhone trials can determine speaking/silent-mouthing sensitivity, false triggers and onset clipping. Measure timestamps and compare resting, chewing, walking and speaking trials before considering auto-start. Source: https://developer.apple.com/documentation/coremotion/cmheadphonemotionmanager

Remaining acceptance work: speaker-disjoint silent-phone clips and transcripts, fixed held-out split, repeated isolated Mac runs with compute-plan profiling, simulator latency, physical iPhone thermal/memory/latency testing, and labeled AirPods trials. No merge or release.
