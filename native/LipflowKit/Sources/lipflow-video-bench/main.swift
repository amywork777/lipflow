// lipflow-video-bench MODELS_DIR BENCH_DIR REPO_ROOT
//
// The whole native pipeline on the benchmark videos: Apple Vision landmarks instead of MediaPipe.
//   MODELS_DIR: LipflowEncoder / LipflowDecoder / LipflowLM (.mlmodelc or .mlpackage) + tokens.txt
//   BENCH_DIR:  bench.json from `native/export/dump_bench.py` ("video", "start", "end", "text",
//               "nbest" = the Python app's 5-best on its MediaPipe crops, "file" = those crops)
//   REPO_ROOT:  where "video" paths (e.g. samples/2016-03-12.mov) are relative to
// For each sentence, like `lipflow/offline.py` `load_clip` + `lipflow/bench.py`: the frames from
// `start` to `end` (AVAssetReader, BGRA), timestamps `start + i / fps`; per frame FaceTracker, the
// face region as the app keeps it (`FaceTracker.Observation.faceBox`, the last box when no face is
// found) and the anchors; then MouthCrops.make -> LipReader.encode -> read(nbest: 5).
// Prints the WER with Vision landmarks against the WER of the Python nbest[0] (MediaPipe crops), the
// face-found ratio, Vision's time per frame and, for the first 3 sentences, how far the Vision crops
// are from the MediaPipe crops. A measurement: always exits 0 once it has run.
import Foundation

#if canImport(AVFoundation) && canImport(CoreML) && canImport(Vision)
import AVFoundation
import CoreMedia
import LipflowKit

struct BenchItem: Decodable {
    let file: String
    let frames: Int
    let text: String
    let nbest: [String]
    let video: String
    let start: Double
    let end: Double
}

func fail(_ message: String) -> Never {
    FileHandle.standardError.write((message + "\n").data(using: .utf8)!)
    exit(2)
}

func milliseconds(since start: DispatchTime) -> Double {
    Double(DispatchTime.now().uptimeNanoseconds - start.uptimeNanoseconds) / 1e6
}

/// One clip's frames, as the capture would record them.
struct ClipFrames {
    var times: [Double] = []
    var frames: [GrayFrame] = []
    var anchors: [Anchors?] = []
    var visionMs = 0.0
}

/// The `load_clip` frames of `url` between `start` and `end`, through FaceTracker.
func readClip(url: URL, start: Double, end: Double, tracker: FaceTracker) async throws -> ClipFrames {
    let asset = AVURLAsset(url: url)
    guard let track = try await asset.loadTracks(withMediaType: .video).first else {
        throw LipflowError.badInput("no video track in \(url.path)")
    }
    let (rate, range, transform) = try await track.load(.nominalFrameRate, .timeRange, .preferredTransform)
    if !transform.isIdentity {
        print("    note: \(url.lastPathComponent) has a rotation/transform \(transform); frames are used as stored")
    }
    let fps = Double(rate) > 0 ? Double(rate) : 25.0  // OpenCV: CAP_PROP_FPS or 25
    let timing = VideoClipTiming(fps: fps, start: start, end: end)
    let first = timing.firstFrame, count = timing.frameCount
    let trackStart = range.start.seconds

    let reader = try AVAssetReader(asset: asset)
    let output = AVAssetReaderTrackOutput(track: track, outputSettings: [
        kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA,
    ])
    output.alwaysCopiesSampleData = false
    reader.add(output)
    // decode only around the clip: from two frames before its first frame to two after its last
    let from = trackStart + (Double(first) - 2) / fps, to = trackStart + (Double(first + count) + 2) / fps
    reader.timeRange = CMTimeRange(start: CMTime(seconds: max(from, trackStart), preferredTimescale: 600_000),
                                   end: CMTime(seconds: to, preferredTimescale: 600_000))
    guard reader.startReading() else { throw reader.error ?? LipflowError.badInput("cannot read \(url.path)") }

    // (frame index, grey frame, anchors), processed as decoded, put in order afterwards
    var got: [(index: Int, frame: GrayFrame, anchors: Anchors?)] = []
    var box: FaceBox?  // the app keeps the last face box for frames without a face
    var visionMs = 0.0
    while let sample = output.copyNextSampleBuffer() {
        guard let pixelBuffer = CMSampleBufferGetImageBuffer(sample) else { continue }
        let pts = CMSampleBufferGetPresentationTimeStamp(sample).seconds
        let index = Int(((pts - trackStart) * fps).rounded())
        guard index >= first && index < first + count else { continue }
        let t0 = DispatchTime.now()
        let face = tracker.detect(pixelBuffer)
        visionMs += milliseconds(since: t0)
        if let face { box = face.faceBox }
        guard let gray = GrayFrame(pixelBuffer: pixelBuffer, box: box) else {
            throw LipflowError.badInput("unsupported pixel format in \(url.path)")
        }
        got.append((index, gray, face?.anchors))
    }
    if reader.status == .failed { throw reader.error ?? LipflowError.badInput("reading \(url.path) failed") }
    got.sort { $0.index < $1.index }

    var clip = ClipFrames()
    clip.visionMs = visionMs
    for (i, f) in got.enumerated() {
        clip.times.append(timing.time(ofClipFrame: i))
        clip.frames.append(f.frame)
        clip.anchors.append(f.anchors)
    }
    return clip
}

let args = CommandLine.arguments
guard args.count == 4 else { fail("usage: lipflow-video-bench MODELS_DIR BENCH_DIR REPO_ROOT") }
let modelsDir = URL(fileURLWithPath: args[1]), benchDir = URL(fileURLWithPath: args[2])
let repoRoot = URL(fileURLWithPath: args[3])

let items: [BenchItem]
do {
    items = try JSONDecoder().decode([BenchItem].self, from: Data(contentsOf: benchDir.appendingPathComponent("bench.json")))
} catch {
    fail("cannot read \(benchDir.path)/bench.json (needs \"video\", \"start\", \"end\": dump_bench.py): \(error)")
}

let lipReader: LipReader
do {
    lipReader = try LipReader(models: modelsDir, beam: 4)
    try lipReader.warmup()
} catch {
    fail("cannot load the models from \(modelsDir.path): \(error)")
}
print("models ready (encoder compute units: \(lipReader.models.encoderUnits))")
let tracker = FaceTracker()

var visionErrors = 0, pythonErrors = 0, words = 0
var framesTotal = 0, framesWithFace = 0, visionMsTotal = 0.0
var failed = 0
for (n, item) in items.enumerated() {
    // "video" is a path relative to the repo; older dumps hold only the video's name
    let videoPath = item.video.hasSuffix(".mov") || item.video.contains("/") ? item.video : "samples/\(item.video).mov"
    let url = repoRoot.appendingPathComponent(videoPath)
    let pyTop = item.nbest.first ?? ""
    let pe = WordErrorRate.errors(hypothesis: pyTop, reference: item.text)
    pythonErrors += pe.errors
    words += pe.words
    do {
        let clip = try await readClip(url: url, start: item.start, end: item.end, tracker: tracker)
        let found = clip.anchors.lazy.filter { $0 != nil }.count
        framesTotal += clip.frames.count
        framesWithFace += found
        visionMsTotal += clip.visionMs
        let side = MouthCrops.crop * MouthCrops.crop
        var top = ""
        var count = 0
        if let crops = MouthCrops.make(times: clip.times, frames: clip.frames, anchors: clip.anchors) {
            count = crops.count / side
            let encoded = try lipReader.encode(crops: crops, count: count)
            top = try lipReader.read(encoded, nbest: 5).first ?? ""
            if n < 3, let mp = try? Data(contentsOf: benchDir.appendingPathComponent(item.file)) {
                let m = min(count, mp.count / side)
                var sum = 0
                mp.withUnsafeBytes { raw in
                    let p = raw.bindMemory(to: UInt8.self)
                    for i in 0..<(m * side) { sum += abs(Int(crops[i]) - Int(p[i])) }
                }
                print(String(format: "    crops vs MediaPipe: %.1f grey levels mean |diff| over %d frames (Vision %d, MediaPipe %d)",
                             Double(sum) / Double(max(m * side, 1)), m, count, mp.count / side))
            }
        }
        let e = WordErrorRate.errors(hypothesis: top, reference: item.text)
        visionErrors += e.errors
        print(String(format: "[%2d/%d] vision %d/%d wrong, mediapipe %d  (faces %d/%d frames, %d crops)", n + 1, items.count,
                     e.errors, e.words, pe.errors, found, clip.frames.count, count))
        print("    vision:    \(top)")
        print("    mediapipe: \(pyTop)")
        print("    ref:       \(item.text)")
    } catch {
        failed += 1
        visionErrors += pe.words  // nothing read: every word wrong
        print("[\(n + 1)/\(items.count)] FAILED \(url.path): \(error)")
    }
}

let visionWER = 100 * Double(visionErrors) / Double(max(words, 1))
let mediapipeWER = 100 * Double(pythonErrors) / Double(max(words, 1))
print("")
print("\(items.count) sentences\(failed > 0 ? " (\(failed) failed)" : "")")
print(String(format: "  faces found  %.1f%% of %d frames", 100 * Double(framesWithFace) / Double(max(framesTotal, 1)), framesTotal))
print(String(format: "  Vision       %.1f ms per frame", visionMsTotal / Double(max(framesTotal, 1))))
print(String(format: "VISION WER %.2f%% vs MEDIAPIPE %.2f%%", visionWER, mediapipeWER))
#else
print("macOS only")
#endif
