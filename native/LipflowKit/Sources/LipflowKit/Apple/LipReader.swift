#if canImport(CoreML)
import CoreML
import Foundation
import OSLog

/// Mouth crops -> text with the Core ML models. Mirrors `lipflow/vsr.py` `LipReader`
/// (`encode`, `greedy`, `beam_search(enc, nbest)`), with the beam search of `BeamSearch`.
/// Use from one thread at a time, except `prewarm`, which runs on its own queue alongside.
public final class LipReader {
    /// An encoded clip: what the preview and the beam search read.
    public struct Encoded {
        public let frames: Int
        /// The encoder length the clip was padded to (`EncoderBuckets.sizes`).
        public let bucket: Int
        /// `frames x vocab` CTC log-probabilities.
        public let ctcLogp: [Float]
        /// The decoder's cross-attention keys/values (12, 12, frames, 64).
        public let memKV: MLMultiArray
    }

    public let tokens: Tokens
    public let beam: Int
    public let models: CoreMLModels

    private let prewarmQueue = DispatchQueue(label: "com.lipflow.encoder-prewarm", qos: .utility)
    private static let log = Logger(subsystem: "com.lipflow", category: "CoreML")

    /// `models`: a folder with LipflowEncoder/Decoder/LM (`.mlmodelc`, or `.mlpackage` compiled on
    /// load) and `tokens.txt`.
    public init(models: URL, beam: Int = 4) throws {
        tokens = try Tokens(contentsOf: models.appendingPathComponent("tokens.txt"))
        self.beam = beam
        self.models = try CoreMLModels(folder: models)
    }

    /// One short clip through every model, so the first real read does not pay for loading.
    /// Then call `prewarm()` for the encoder's other common lengths.
    public func warmup() throws {
        let e = try encode(crops: [UInt8](repeating: 0, count: 25 * 96 * 96), count: 25)
        _ = preview(e)
        _ = try read(e, nbest: 1)
    }

    /// Prepares the encoder for clips of up to 10 s in the background, so the Neural Engine compiles
    /// those lengths before the first dictation instead of during it: one prediction (on zero frames)
    /// per bucket in `buckets` the encoder hasn't run at yet, smallest first. Real `encode` calls take
    /// priority: prewarming waits between buckets while one is pending, and an `encode` waits at most
    /// for the one prediction in progress. `completion` (on the prewarm queue) gets the milliseconds
    /// per bucket prepared, or the error that stopped it (a failure on the Neural Engine also moves the
    /// encoder to the CPU, as for a real clip). Nothing to do when the encoder runs on the CPU only.
    public func prewarm(buckets: [Int] = EncoderBuckets.common,
                        completion: ((Result<[(bucket: Int, milliseconds: Double)], Error>) -> Void)? = nil) {
        prewarmQueue.async { [models] in
            var done: [(bucket: Int, milliseconds: Double)] = []
            do {
                for b in Set(buckets).sorted() {
                    while models.encodeWaiting { Thread.sleep(forTimeInterval: 0.05) }
                    if let ms = try models.prewarm(bucket: b) { done.append((b, ms)) }
                }
                let summary = done.map { "\($0.bucket): \(Int($0.milliseconds)) ms" }.joined(separator: ", ")
                Self.log.info("encoder prewarmed [\(summary, privacy: .public)]")
                completion?(.success(done))
            } catch {
                Self.log.error("encoder prewarm: \(error.localizedDescription, privacy: .public)")
                completion?(.failure(error))
            }
        }
    }

    /// The same, synchronously on the calling thread (the benchmark).
    public func prewarmNow(buckets: [Int] = EncoderBuckets.common) throws -> [(bucket: Int, milliseconds: Double)] {
        var done: [(bucket: Int, milliseconds: Double)] = []
        for b in Set(buckets).sorted() {
            if let ms = try models.prewarm(bucket: b) { done.append((b, ms)) }
        }
        return done
    }

    /// `count` 96x96 uint8 mouth crops (25 fps) -> encoder outputs. The encoder accepts 8 to 1500
    /// frames, padded to the smallest of its lengths that holds them (`EncoderBuckets`).
    /// CoreMLModels retries recoverable encoder failures on the CPU.
    public func encode(crops: [UInt8], count: Int) throws -> Encoded {
        guard (EncoderBuckets.minFrames...EncoderBuckets.maxFrames).contains(count) else {
            throw LipflowError.badInput("the encoder takes \(EncoderBuckets.minFrames) to \(EncoderBuckets.maxFrames) frames, got \(count)")
        }
        guard crops.count >= count * MouthCrops.crop * MouthCrops.crop else {
            throw LipflowError.badInput("\(crops.count) bytes is fewer than \(count) crops of 96x96")
        }
        let out = try models.encode(crops: crops, count: count)
        guard out.vocab == tokens.count else {
            throw LipflowError.model("the encoder has \(out.vocab) outputs, tokens.txt \(tokens.count)")
        }
        return Encoded(frames: count, bucket: out.bucket, ctcLogp: out.ctcLogp, memKV: out.memKV)
    }

    /// Greedy CTC (the live preview). The vocabulary is upper case.
    public func preview(_ e: Encoded) -> String {
        CTCGreedy.decode(logp: e.ctcLogp, frames: e.frames, tokens: tokens)
    }

    /// The joint beam search: up to `nbest` distinct texts, best first (`LipReader.beam_search`).
    public func read(_ e: Encoded, nbest: Int = 5) throws -> [String] {
        let hyps = try search(e, nbest: nbest)
        var texts: [String] = []
        for h in hyps.prefix(max(nbest, 1)) {
            let t = tokens.text(for: h.yseq)
            if !texts.contains(t) { texts.append(t) }
        }
        return texts
    }

    /// The beam search's ended hypotheses, best first (only the first `nbest` are exact).
    public func search(_ e: Encoded, nbest: Int = 5) throws -> [Hypothesis] {
        let decoder = CoreMLDecoder(model: models.decoder, memKV: e.memKV, vocab: tokens.count)
        let lm = CoreMLLM(model: models.lm, vocab: tokens.count)
        let search = BeamSearch(decoder: decoder, lm: lm, vocab: tokens.count, sos: tokens.sos, eos: tokens.eos,
                                blank: tokens.blank, config: BeamSearch.Config(beam: beam))
        let start = DispatchTime.now()
        let hyps = try search.search(ctcLogp: e.ctcLogp, frames: e.frames, nbest: max(nbest, 1))
        lastProfile = BeamProfile(seconds: Double(DispatchTime.now().uptimeNanoseconds - start.uptimeNanoseconds) / 1e9,
                                  decoder: decoder.timing, lm: lm.timing, scorerSeconds: search.scorerSeconds)
        return hyps
    }

    /// Where the last beam search's time went (lipflow-bench).
    public private(set) var lastProfile: BeamProfile?
}

/// A beam search's time: in the decoder's and LM's steps (and of that, inside Core ML), the wall
/// time of those steps together (they run side by side), and the rest (CTC prefix scoring, top-k,
/// cache bookkeeping).
public struct BeamProfile {
    public var seconds: Double
    public var decoder: StepTiming
    public var lm: StepTiming
    public var scorerSeconds: Double
    public var otherSeconds: Double { seconds - scorerSeconds }
}
#endif
