import Foundation

/// One step of an autoregressive scorer that sees the whole vocabulary (the attention decoder or
/// the language model), for a batch of hypotheses of the same length.
public protocol StepModel: AnyObject {
    /// The K/V cache shape: `2 * layers` slices, heads, head size.
    var cacheSlices: Int { get }
    var cacheHeads: Int { get }
    var cacheDim: Int { get }
    /// - Parameters:
    ///   - tokens: the last token of each hypothesis (`B` of them).
    ///   - position: that token's position (0 for sos). The LM ignores it.
    ///   - cache: the K/V of the earlier positions (`length` 0 at the first step; see
    ///     `KVCache.modelInput` for what the model is given then).
    /// - Returns: log-probabilities `B x V` (row-major) and this position's K/V,
    ///   `(slices, B, heads, 1, dim)`.
    func step(tokens: [Int32], position: Int, cache: KVCache) throws -> StepOutput
}

public struct StepOutput {
    public var logp: [Float]
    public var newKV: [Float]
    public init(logp: [Float], newKV: [Float]) {
        self.logp = logp
        self.newKV = newKV
    }
}

public extension StepModel {
    func emptyCache(batch: Int = 1) -> KVCache {
        KVCache(slices: cacheSlices, heads: cacheHeads, dim: cacheDim, batch: batch)
    }
}

/// A finished (or running) hypothesis: `yseq` starts with sos and ends with eos once ended.
public struct Hypothesis: Equatable {
    public var yseq: [Int]
    /// The weighted total that the search ranks by.
    public var score: Float
    /// The unweighted sums of each scorer (`Hypothesis.scores` in ESPnet).
    public var decoderScore: Float, ctcScore: Float, lmScore: Float

    public init(yseq: [Int], score: Float, decoderScore: Float = 0, ctcScore: Float = 0, lmScore: Float = 0) {
        self.yseq = yseq
        self.score = score
        self.decoderScore = decoderScore
        self.ctcScore = ctcScore
        self.lmScore = lmScore
    }
}

/// The joint CTC/attention beam search of the Python app: ESPnet's `BatchBeamSearch`
/// (`espnet/nets/batch_beam_search.py`, `beam_search.py`) as configured in `lipflow/vsr.py`, as
/// specified by `native/export/reference.py` `beam_search`.
///
/// Each step, for the running hypotheses (all the same length):
/// 1. the decoder and the LM score the full vocabulary;
/// 2. the top `preBeam` (= int(1.5 * beam)) tokens of each hypothesis by decoder score are scored
///    by CTC prefix scoring; eos always gets its CTC score, every other token logzero - s_prev;
/// 3. `0.9 * decoder + 0.3 * lm + 0.1 * ctc + running score`, in float32 and in that order;
/// 4. the global top `beam` over (hypothesis, token), with `torch.topk`'s order (`TopK`);
/// 5. hypotheses ending in eos (and, at the last step `maxlen - 1`, `maxlen = min(T, 512)`, all of
///    them, with eos appended) move to the ended list;
/// 6. stop once the n-best is settled (`BeamSearch.settled`), at `end_detect(M=3, D_end=-10)`, or
///    when no hypothesis is left.
/// The result is every ended hypothesis, best first (a stable sort, as Python's).
public final class BeamSearch {
    public struct Config {
        public var beam = 4
        public var decoderWeight: Float = 0.9
        public var ctcWeight: Float = 0.1
        public var lmWeight: Float = 0.3
        public var preBeamRatio = 1.5
        /// `end_detect`'s M and D_end (`np.log(1 * np.exp(-10))`, which is exactly -10.0).
        public var endDetectM = 3
        public var endDetectD = -10.0
        /// `BeamSearch.SETTLE_MARGIN`
        public var settleMargin = 0.01
        /// At most `min(T, maxLength)` steps: the decoder's position table has 512 rows
        /// (`reference.py` MAX_LEN; ESPnet's maxlen is T, never reached in practice).
        public var maxLength = 512
        /// How equal scores are ranked in the pre-beam and the global top-beam: `.torch` (ESPnet's
        /// `torch.topk`, the default) or `.lowerIndexFirst` (`reference.py`'s stable argsort). They
        /// only differ on exact ties.
        public var ties: TopK.TieOrder = .torch
        /// Run the decoder's and the LM's step at the same time (on two threads). They read the
        /// same tokens and their own caches, so the result is the same either way; the time of a
        /// step becomes the slower of the two instead of their sum.
        public var concurrentScorers = true

        public init(beam: Int = 4) { self.beam = beam }

        public var preBeam: Int { Int(preBeamRatio * Double(beam)) }
    }

    public let decoder: any StepModel
    public let lm: (any StepModel)?
    public let vocab: Int, sos: Int, eos: Int, blank: Int
    public var config: Config
    /// Wall time the last `search` spent in the decoder's and LM's steps, together: with
    /// `concurrentScorers` less than the sum of their own times (lipflow-bench's breakdown).
    public private(set) var scorerSeconds = 0.0

    public init(decoder: any StepModel, lm: (any StepModel)?, vocab: Int, sos: Int, eos: Int, blank: Int = 0,
                config: Config = Config()) {
        self.decoder = decoder
        self.lm = lm
        self.vocab = vocab
        self.sos = sos
        self.eos = eos
        self.blank = blank
        self.config = config
    }

    struct Running {
        var hyp: Hypothesis
        var ctc: CTCPrefixScorer.State?
    }

    /// Decode one utterance. `ctcLogp` is `frames x vocab` (the encoder's `ctc_logp`); `maxlen` is
    /// `frames`. `nbest > 0` enables the early stop once the `nbest` best are settled
    /// (`LipReader.beam_search` passes `max(nbest, 1)`); only those first `nbest` are then exact.
    public func search(ctcLogp: [Float], frames: Int, nbest: Int = 5) throws -> [Hypothesis] {
        guard frames > 0 else { return [] }
        precondition(ctcLogp.count >= frames * vocab, "ctcLogp must be frames x vocab")
        let V = vocab
        let ctc = CTCPrefixScorer(logp: ctcLogp, frames: frames, vocab: V, blank: blank, eos: eos)
        let useLM = lm != nil && config.lmWeight != 0
        let wd = config.decoderWeight, wc = config.ctcWeight, wl = config.lmWeight
        let maxlen = min(frames, config.maxLength)
        let doPreBeam = config.preBeam < V

        var running = [Running(hyp: Hypothesis(yseq: [sos], score: 0), ctc: nil)]
        var decCache = decoder.emptyCache()
        var lmCache = useLM ? lm!.emptyCache() : nil
        var ended: [Hypothesis] = []
        scorerSeconds = 0

        for i in 0..<maxlen {
            let B = running.count
            let tokens = running.map { Int32($0.hyp.yseq[$0.hyp.yseq.count - 1]) }
            let position = running[0].hyp.yseq.count - 1
            let dec: StepOutput, lmOut: StepOutput?
            let scorersStart = DispatchTime.now().uptimeNanoseconds
            if useLM && config.concurrentScorers {
                let lmIn = lmCache!, decIn = decCache
                (dec, lmOut) = try Self.concurrently(
                    { try self.decoder.step(tokens: tokens, position: position, cache: decIn) },
                    { try self.lm!.step(tokens: tokens, position: position, cache: lmIn) })
            } else {
                dec = try decoder.step(tokens: tokens, position: position, cache: decCache)
                lmOut = useLM ? try lm!.step(tokens: tokens, position: position, cache: lmCache!) : nil
            }
            scorerSeconds += Double(DispatchTime.now().uptimeNanoseconds - scorersStart) / 1e9
            precondition(dec.logp.count == B * V, "decoder logp must be B x V")
            if let lmOut { precondition(lmOut.logp.count == B * V, "LM logp must be B x V") }

            // weighted_scores = 0 + 0.9 * decoder (+ 0.3 * lm), float32 like PyTorch
            var weighted = [Float](repeating: 0, count: B * V)
            for j in 0..<(B * V) { weighted[j] += wd * dec.logp[j] }
            if let lmOut { for j in 0..<(B * V) { weighted[j] += wl * lmOut.logp[j] } }

            // pre-beam on the decoder scores, then CTC prefix scores of those tokens
            let ids: [[Int]] = (0..<B).map { h in
                if !doPreBeam { return Array(0..<V) }
                return dec.logp.withUnsafeBufferPointer { p in
                    TopK.indices(UnsafeBufferPointer(rebasing: p[(h * V)..<((h + 1) * V)]), k: config.preBeam,
                                 ties: config.ties)
                }
            }
            let ctcStep = ctc.score(lastTokens: tokens.map { Int($0) }, outputLength: i,
                                    states: i == 0 ? nil : running.map { $0.ctc! }, ids: ids)
            var ctcFull = [Float](repeating: 0, count: B * V)
            for h in 0..<B {
                let row = ctcStep.row(h, vocab: V)
                for v in 0..<V { ctcFull[h * V + v] = row[v] }
            }
            for j in 0..<(B * V) { weighted[j] += wc * ctcFull[j] }
            for h in 0..<B {
                let s = running[h].hyp.score
                for v in 0..<V { weighted[h * V + v] += s }
            }

            // global top-beam over (hypothesis, token)
            let top = weighted.withUnsafeBufferPointer { TopK.indices($0, k: config.beam, ties: config.ties) }
            var best: [(Running, prev: Int)] = []
            for j in top {
                let prev = j / V, token = j % V
                let p = running[prev].hyp
                let hyp = Hypothesis(
                    yseq: p.yseq + [token], score: weighted[j],
                    decoderScore: p.decoderScore + dec.logp[j],
                    ctcScore: p.ctcScore + ctcFull[j],
                    lmScore: useLM ? p.lmScore + lmOut!.logp[j] : p.lmScore)
                best.append((Running(hyp: hyp, ctc: ctcStep.state(hyp: prev, token: token)), prev))
            }

            // post_process: at the last step every hypothesis ends (eos appended, as reference.py
            // does; ESPnet appends a second eos to one that already ends in eos, which changes
            // neither its score nor its text); ended hypotheses leave the beam
            if i == maxlen - 1 {
                for k in best.indices where best[k].0.hyp.yseq.last != eos { best[k].0.hyp.yseq.append(eos) }
            }
            var kept: [Running] = [], keptPrev: [Int] = []
            for (r, prev) in best {
                if r.hyp.yseq[r.hyp.yseq.count - 1] == eos {
                    ended.append(r.hyp)
                } else {
                    kept.append(r)
                    keptPrev.append(prev)
                }
            }
            running = kept
            decCache = decCache.appending(dec.newKV, gathering: keptPrev)
            if let lmOut { lmCache = lmCache!.appending(lmOut.newKV, gathering: keptPrev) }

            if nbest > 0 && settled(running: running.map { $0.hyp }, ended: ended, nbest: nbest) { break }
            if endDetect(ended, i: i) { break }
            if running.isEmpty { break }
        }
        return BeamSearch.sortedByScore(ended)
    }

    /// `BeamSearch.settled`: no running hypothesis can still enter the `nbest` best ended ones
    /// (scores only go down while a hypothesis grows when no weight is negative).
    /// `a` and `b` on two threads; both results, or the first error (`a`'s, then `b`'s).
    static func concurrently<A, B>(_ a: () throws -> A, _ b: () throws -> B) throws -> (A, B) {
        var ra: Result<A, Error>?, rb: Result<B, Error>?
        DispatchQueue.concurrentPerform(iterations: 2) { i in
            if i == 0 { ra = Result { try a() } } else { rb = Result { try b() } }
        }
        return (try ra!.get(), try rb!.get())
    }

    func settled(running: [Hypothesis], ended: [Hypothesis], nbest: Int) -> Bool {
        if ended.count < nbest { return false }
        if config.decoderWeight < 0 || config.ctcWeight < 0 || config.lmWeight < 0 { return false }
        if running.isEmpty { return true }
        let kth = ended.map { Double($0.score) }.sorted(by: >)[nbest - 1]
        let bestRunning = running.map { Double($0.score) }.max()!
        return bestRunning < kth - config.settleMargin
    }

    /// `espnet/nets/e2e_asr_common.py` `end_detect`: true when, for each of the last M lengths
    /// (`i - m`, counting sos and eos), the best ended hypothesis of that length is more than
    /// |D_end| below the best ended overall.
    func endDetect(_ ended: [Hypothesis], i: Int) -> Bool {
        guard !ended.isEmpty else { return false }
        let best = ended.map { Double($0.score) }.max()!
        var count = 0
        for m in 0..<config.endDetectM {
            let same = ended.filter { $0.yseq.count == i - m }
            if let bestSame = same.map({ Double($0.score) }).max(), bestSame - best < config.endDetectD {
                count += 1
            }
        }
        return count == config.endDetectM
    }

    /// Python's `sorted(hyps, key=score, reverse=True)`: best first, ties in their original order.
    public static func sortedByScore(_ hyps: [Hypothesis]) -> [Hypothesis] {
        hyps.indices.sorted { a, b in
            hyps[a].score != hyps[b].score ? hyps[a].score > hyps[b].score : a < b
        }.map { hyps[$0] }
    }
}
