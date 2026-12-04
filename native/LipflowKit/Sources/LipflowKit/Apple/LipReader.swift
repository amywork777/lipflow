#if canImport(CoreML)
import CoreML
import Foundation

/// Mouth crops -> text with the Core ML models. Mirrors `lipflow/vsr.py` `LipReader`
/// (`encode`, `greedy`, `beam_search(enc, nbest)`), with the beam search of `BeamSearch`.
/// Use from one thread at a time.
public final class LipReader {
    /// An encoded clip: what the preview and the beam search read.
    public struct Encoded {
        public let frames: Int
        /// `frames x vocab` CTC log-probabilities.
        public let ctcLogp: [Float]
        /// The decoder's cross-attention keys/values (12, 12, frames, 64).
        public let memKV: MLMultiArray
    }

    public let tokens: Tokens
    public let beam: Int
    public let models: CoreMLModels

    /// `models`: a folder with LipflowEncoder/Decoder/LM (`.mlmodelc`, or `.mlpackage` compiled on
    /// load) and `tokens.txt`.
    public init(models: URL, beam: Int = 4) throws {
        tokens = try Tokens(contentsOf: models.appendingPathComponent("tokens.txt"))
        self.beam = beam
        self.models = try CoreMLModels(folder: models)
    }

    /// One short clip through every model, so the first real read does not pay for loading.
    public func warmup() throws {
        let e = try encode(crops: [UInt8](repeating: 0, count: 25 * 96 * 96), count: 25)
        _ = preview(e)
        _ = try read(e, nbest: 1)
    }

    /// `count` 96x96 uint8 mouth crops (25 fps) -> encoder outputs. The encoder accepts 8 to 1500
    /// frames. If the Neural Engine's float16 overflows (non-finite outputs), the encoder is moved to
    /// `.cpuAndGPU` for good and the clip encoded again.
    public func encode(crops: [UInt8], count: Int) throws -> Encoded {
        guard (8...1500).contains(count) else {
            throw LipflowError.badInput("the encoder takes 8 to 1500 frames, got \(count)")
        }
        guard crops.count >= count * MouthCrops.crop * MouthCrops.crop else {
            throw LipflowError.badInput("\(crops.count) bytes is fewer than \(count) crops of 96x96")
        }
        var out = try models.encode(crops: crops, count: count)
        if models.encoderUnits == .all && !out.ctcLogp.allSatisfy({ $0.isFinite }) {
            try models.reloadEncoder(units: .cpuAndGPU)
            out = try models.encode(crops: crops, count: count)
        }
        guard out.vocab == tokens.count else {
            throw LipflowError.model("the encoder has \(out.vocab) outputs, tokens.txt \(tokens.count)")
        }
        return Encoded(frames: count, ctcLogp: out.ctcLogp, memKV: out.memKV)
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
        return try search.search(ctcLogp: e.ctcLogp, frames: e.frames, nbest: max(nbest, 1))
    }
}
#endif
