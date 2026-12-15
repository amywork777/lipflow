# Lipflow iOS prototype

A foreground, offline SwiftUI app: front camera → hold to mouth (maximum 10 seconds) → aligned grayscale mouth crops → int8-weight Core ML visual encoder + CTC → clipboard. No microphone, language model, server, or keyboard extension. Edit the transcript before using it.

## Build

Requires Apple Silicon Mac, Xcode with an iOS Simulator runtime, uv, and XcodeGen. From the repository root, run `ios/tools/bootstrap.sh`, then:

```sh
xcodebuild -project ios/Lipflow.xcodeproj -scheme Lipflow \
  -sdk iphonesimulator -destination 'generic/platform=iOS Simulator' \
  -derivedDataPath ios/DerivedData build
xcodebuild -project ios/Lipflow.xcodeproj -scheme Lipflow \
  -destination 'platform=iOS Simulator,id=YOUR_SIMULATOR_UUID' \
  -derivedDataPath ios/DerivedData test
```

Large model packages and the MediaPipe task are generated/downloaded, not committed. Bootstrap fetches public upstream weights and samples; expect multiple GB of disk usage. The Xcode project and `project.yml` are both included; regenerate after assets are produced. Device signing must be configured explicitly by the owner; no device installation is part of this prototype.

MediaPipe is the official 1.2.3 binary distribution pinned by SHA256 in `MediaPipeBinary/Package.swift`, copied from upstream revision `d82af658d4f449242a74972bf8e968e8162570ba` to avoid cloning its large source history. Its wrapper and privacy manifest are upstream files. OpenCV 4.10.0 uses the checksum-pinned yeatse/opencv-spm XCFramework distribution, supporting device and arm64 Simulator.

## Preprocessing and inference

`Camera.swift` uses exactly the eye, nose and lip indices in `lipflow/face.py`, unmirrored upright BGRA capture, and MediaPipe video-mode landmarks. On release, timestamps are resampled with the same next-frame 25 fps rule. `ROI.mm` ports interpolation, ±6-frame smoothing, centroid correction, LMEDS similarity transform, 256px warp and 96px crop using OpenCV. The model input is the 88px center crop, divided by 255, normalized with mean 0.421 and standard deviation 0.165, in B,C,T,H,W order.

`convert.py` merges optional Mac personalization into the stock checkpoint, exports only the encoder and CTC projection, converts to FP16 ML Program, then applies per-channel symmetric int8 weight compression. Activations remain floating point. The export-only relative-position shift uses an equivalent reshape and query-length slice, avoiding a Simulator backend discrepancy in dynamic integer division. Desktop inference source stays unchanged. Clip lengths are bounded to 10–250 frames. Greedy CTC removes blank tokens and adjacent repetitions, preserves repeats separated by blanks, and detokenizes SentencePiece word boundaries.

## Personalization and shortcuts

Train on Mac using the existing Lipflow face-training flow. Export its `vsr_face.pth` explicitly:

```sh
PYTHONPATH=. ios/.venv/bin/python ios/tools/convert.py \
  --personal /path/to/exported/vsr_face.pth \
  --output /path/to/PersonalVisualCTC.mlpackage
```

Transfer that package to Files on iPhone. In Setup, choose **Import personalized model**. The app compiles and validates its metadata/interface before replacing the installed personal model. **Use stock model** removes only this app's imported model. It never reads the Mac user's Lipflow settings or personal data automatically.

Shortcuts exposes **Record with Lipflow**; assign it to the Action Button. It opens the app and starts recording after camera authorization. Tap Stop, or wait for the 10-second cap. Backgrounding cancels capture and drops buffered frames. Successful transcripts copy automatically. iOS does not let this app insert text at another app's cursor or use a camera inside a custom keyboard.

## Verification and limits

See `reports/parity.json` for actual conversion size, framewise argmax agreement, transcripts, WER and Mac CPU inference timing. Simulator inference explicitly uses CPU; device builds request all Core ML compute units. References are public White House subtitles, uppercase with punctuation removed and 1943 expanded as “nineteen forty three.” Two clips are a smoke test, not an accuracy benchmark. They contain spoken speech, not silent iPhone mouthing. Do not interpret Mac timing as iPhone latency.

Swift unit tests cover CTC, resampling, normalization, ROI parity against a Python-generated fixture with missing landmarks, and real bundled-sample Core ML inference at the sample length and both supported time bounds. The UI test exercises Setup and bundled-sample decoding and attaches screenshots. Simulator offers a clearly labeled public-sample decode button; it cannot validate front-camera quality, thermal behavior, real-device latency, or the physical Action Button. Live camera and personalized-model import need physical-device acceptance testing.

## Attribution

Existing model/license notices in the repository apply. MediaPipe and OpenCV are Apache-2.0 projects. The binary manifest/wrapper/privacy files are copied from google-ai-edge/mediapipe. The test sample crops derive from the public-domain White House addresses fetched by `scripts/download-models.sh`.
