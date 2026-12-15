// lipflow-bench MODELS_DIR BENCH_DIR
//
// The Core ML pipeline on the benchmark sentences written by `native/export/dump_bench.py`,
// compared with the Python app's answers.
//   MODELS_DIR: LipflowEncoder / LipflowDecoder / LipflowLM (.mlmodelc or .mlpackage) + tokens.txt
//   BENCH_DIR:  bench.json = [{"file", "frames", "text", "nbest"}] and the raw crops (frames x 96 x 96
//               uint8) of each sentence
// After loading: LipReader.prewarm for the common encoder lengths (the time each bucket took the
// first time). For each sentence: LipReader.encode -> read(nbest: 5). Prints top-1 against the
// reference and the Python n-best, then the WER (as `lipflow/bench.py`), how many top-1 / full 5-best
// lists match Python's, the average encode / beam-search time (split into the decoder, the LM, their
// wall time together, and the rest), and the encode time per bucket (the encoder length each clip was
// padded to). Exits 1 if the WER is more than 1.0 point above the Python WER (from each sentence's
// nbest[0]).
import Foundation

#if canImport(CoreML)
import LipflowKit

struct BenchItem: Decodable {
    let file: String
    let frames: Int
    let text: String
    let nbest: [String]
}

func fail(_ message: String) -> Never {
    FileHandle.standardError.write((message + "\n").data(using: .utf8)!)
    exit(2)
}

func milliseconds(since start: DispatchTime) -> Double {
    Double(DispatchTime.now().uptimeNanoseconds - start.uptimeNanoseconds) / 1e6
}

let args = CommandLine.arguments
guard args.count == 3 else { fail("usage: lipflow-bench MODELS_DIR BENCH_DIR") }
let modelsDir = URL(fileURLWithPath: args[1]), benchDir = URL(fileURLWithPath: args[2])

let items: [BenchItem]
do {
    items = try JSONDecoder().decode([BenchItem].self, from: Data(contentsOf: benchDir.appendingPathComponent("bench.json")))
} catch {
    fail("cannot read \(benchDir.path)/bench.json: \(error)")
}

/// The compute plan, handed back from its Task.
final class PlanBox: @unchecked Sendable { var value: String? }

let reader: LipReader
var t0 = DispatchTime.now()
do {
    reader = try LipReader(models: modelsDir, beam: 4)
    try reader.warmup()
} catch {
    fail("cannot load the models from \(modelsDir.path): \(error)")
}
print(String(format: "models ready in %.2f s (encoder on %@)", milliseconds(since: t0) / 1000,
             CoreMLModels.name(of: reader.models.encoderUnits)))
t0 = DispatchTime.now()
do {
    let warmed = try reader.prewarmNow()
    let list = warmed.map { String(format: "%d: %.0f ms", $0.bucket, $0.milliseconds) }.joined(separator: ", ")
    print(String(format: "prewarmed in %.2f s [%@]", milliseconds(since: t0) / 1000, list))
} catch {
    print("prewarm failed: \(error)")
}
print("encoder after prewarm on \(CoreMLModels.name(of: reader.models.encoderUnits))")
if #available(macOS 14.4, *) {
    let box = PlanBox(), done = DispatchSemaphore(value: 0)
    let dir = modelsDir, units = reader.models.encoderUnits
    Task.detached {
        box.value = await CoreMLModels.computePlan(of: CoreMLModels.encoderName, in: dir, units: units)
        done.signal()
    }
    done.wait()
    print("encoder compute plan: \(box.value ?? "not available")")
}

var swiftErrors = 0, pythonErrors = 0, words = 0
var top1Same = 0, nbestSame = 0
var encodeMs = 0.0, beamMs = 0.0
var bucketMs: [Int: [Double]] = [:]  // encode times per encoder bucket
var beamParts = (decStep: 0.0, decPredict: 0.0, decCalls: 0, lmStep: 0.0, lmPredict: 0.0, lmCalls: 0, scorers: 0.0, other: 0.0)
for (i, item) in items.enumerated() {
    let crops: [UInt8]
    do {
        crops = [UInt8](try Data(contentsOf: benchDir.appendingPathComponent(item.file)))
    } catch {
        fail("cannot read \(item.file): \(error)")
    }
    guard crops.count == item.frames * 96 * 96 else {
        fail("\(item.file): \(crops.count) bytes, expected \(item.frames) x 96 x 96")
    }
    do {
        t0 = DispatchTime.now()
        let encoded = try reader.encode(crops: crops, count: item.frames)
        let ms = milliseconds(since: t0)
        encodeMs += ms
        bucketMs[encoded.bucket, default: []].append(ms)
        t0 = DispatchTime.now()
        let nbest = try reader.read(encoded, nbest: 5)
        beamMs += milliseconds(since: t0)
        if let p = reader.lastProfile {
            beamParts.decStep += p.decoder.stepSeconds; beamParts.decPredict += p.decoder.predictSeconds
            beamParts.decCalls += p.decoder.calls
            beamParts.lmStep += p.lm.stepSeconds; beamParts.lmPredict += p.lm.predictSeconds
            beamParts.lmCalls += p.lm.calls
            beamParts.scorers += p.scorerSeconds
            beamParts.other += p.otherSeconds
        }

        let top = nbest.first ?? "", pyTop = item.nbest.first ?? ""
        let e = WordErrorRate.errors(hypothesis: top, reference: item.text)
        let pe = WordErrorRate.errors(hypothesis: pyTop, reference: item.text)
        swiftErrors += e.errors
        pythonErrors += pe.errors
        words += e.words
        let sameTop = top == pyTop, sameList = nbest == item.nbest
        if sameTop { top1Same += 1 }
        if sameList { nbestSame += 1 }
        let tag = sameList ? "same 5-best" : (sameTop ? "same top-1" : "DIFFERS")
        print(String(format: "[%2d/%d] %d/%d wrong (python %d)  %@  (%d frames -> bucket %d, encode %.0f ms)", i + 1,
                     items.count, e.errors, e.words, pe.errors, tag, item.frames, encoded.bucket, ms))
        print("    swift:  \(top)")
        if !sameTop { print("    python: \(pyTop)") }
        print("    ref:    \(item.text)")
        if sameTop && !sameList {
            print("    swift n-best:  \(nbest)")
            print("    python n-best: \(item.nbest)")
        }
    } catch {
        fail("\(item.file): \(error)")
    }
}

let n = max(items.count, 1)
let wer = 100 * Double(swiftErrors) / Double(max(words, 1))
let pyWer = 100 * Double(pythonErrors) / Double(max(words, 1))
print("")
print("\(items.count) sentences, beam 4")
print(String(format: "  WER          %.2f%% (python %.2f%%)", wer, pyWer))
print("  top-1 same   \(top1Same)/\(items.count)")
print("  5-best same  \(nbestSame)/\(items.count)")
print(String(format: "  encode       %.0f ms per sentence", encodeMs / Double(n)))
print(String(format: "  beam search  %.0f ms per sentence", beamMs / Double(n)))
let perSentence = { (seconds: Double) in seconds * 1000 / Double(n) }
print(String(format: "    decoder    %.0f ms (%.0f ms in Core ML, %.1f calls, %.1f ms per call)",
             perSentence(beamParts.decStep), perSentence(beamParts.decPredict), Double(beamParts.decCalls) / Double(n),
             beamParts.decStep * 1000 / Double(max(beamParts.decCalls, 1))))
print(String(format: "    LM         %.0f ms (%.0f ms in Core ML, %.1f calls, %.1f ms per call)",
             perSentence(beamParts.lmStep), perSentence(beamParts.lmPredict), Double(beamParts.lmCalls) / Double(n),
             beamParts.lmStep * 1000 / Double(max(beamParts.lmCalls, 1))))
print(String(format: "    both       %.0f ms of wall time (the decoder and the LM run side by side)",
             perSentence(beamParts.scorers)))
print(String(format: "    the rest   %.0f ms (CTC prefix scoring, top-k, caches)", perSentence(beamParts.other)))
print("  encode per bucket:")
for (bucket, times) in bucketMs.sorted(by: { $0.key < $1.key }) {
    print(String(format: "    %4d frames: %2d clips, %.0f ms mean, %.0f ms first", bucket, times.count,
                 times.reduce(0, +) / Double(times.count), times[0]))
}
if wer > pyWer + 1.0 {
    print(String(format: "FAIL: WER %.2f%% is more than 1 point above Python's %.2f%%", wer, pyWer))
    exit(1)
}
#else
print("macOS only")
#endif
