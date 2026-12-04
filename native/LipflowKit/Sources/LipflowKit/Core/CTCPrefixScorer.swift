import Foundation

/// CTC prefix scoring for one utterance and a beam of hypotheses that all have the same length.
///
/// A port of `espnet/nets/ctc_prefix_score.py` `CTCPrefixScoreTH._call_fast` for batch 1
/// (`n_bh` = the number of hypotheses) with pre-beam scoring ids, and of the state handling in
/// `espnet/nets/scorers/ctc.py` (`batch_init_state`, `batch_score_partial`, `select_state`).
/// float32 like the PyTorch reference; `log(sum(exp))` sums are accumulated in double.
public final class CTCPrefixScorer {
    public static let logzero: Float = -10_000_000_000.0

    public let frames: Int, vocab: Int, blank: Int, eos: Int
    let logp: [Float]  // frames x vocab, the CTC log-softmax
    /// r^b of the empty prefix: the cumulative sum of the blank log-probabilities
    /// (`torch.cumsum` on the CPU accumulates float32 in double).
    let blankCumsum: [Float]

    /// A hypothesis's CTC state: the forward variables r^n_t, r^b_t of its prefix and the prefix's
    /// log probability `s` (`select_state`: `r[:, :, i, col]`, `log_psi[i, new_id]`).
    public struct State {
        public var rn: [Float]
        public var rb: [Float]
        public var s: Float
    }

    /// The scores of one step (`(log_psi - s_prev)` over the full vocabulary, kept compactly) and
    /// what `select_state` needs.
    public struct Step {
        public let hyps: Int
        public let ids: [[Int]]
        /// `log_psi - s_prev` of each hypothesis's scoring ids (eos and blank already overridden).
        public let partial: [[Float]]
        /// Hypothesis h's score for eos, scored or not: `r_sum[T - 1] - s_prev`.
        public let eosScore: [Float]
        /// Hypothesis h's score for blank and every token it did not score: `logzero - s_prev`.
        public let otherScore: [Float]
        let logPsiPartial: [[Float]]  // raw log_psi of the scoring ids
        let eosLogPsi: [Float]
        let r: [Float]  // (hyp, slot, t, {n, b})
        let frames: Int
        let eos: Int, blank: Int

        /// The full-vocabulary score row of hypothesis h, as `CTCPrefixScoreTH` returns it.
        public func row(_ h: Int, vocab: Int) -> [Float] {
            var out = [Float](repeating: otherScore[h], count: vocab)
            for (s, id) in ids[h].enumerated() { out[id] = partial[h][s] }
            out[eos] = eosScore[h]
            out[blank] = otherScore[h]
            return out
        }

        /// `CTCPrefixScorer.select_state(state, h, token)`. For a token hypothesis h did not score,
        /// PyTorch reads column -1 of the scoring map, i.e. the last scored slot: the same here.
        /// (Only eos can be selected without being scored, and an ended hypothesis's CTC state is
        /// never used again.)
        public func state(hyp h: Int, token: Int) -> State {
            let snum = ids[h].count
            let slot = ids[h].firstIndex(of: token) ?? (snum - 1)
            let s: Float
            if token == blank { s = CTCPrefixScorer.logzero }
            else if token == eos { s = eosLogPsi[h] }
            else if let k = ids[h].firstIndex(of: token) { s = logPsiPartial[h][k] }
            else { s = CTCPrefixScorer.logzero }
            var rn = [Float](repeating: 0, count: frames), rb = [Float](repeating: 0, count: frames)
            let base = (h * snum + slot) * frames * 2
            for t in 0..<frames {
                rn[t] = r[base + 2 * t]
                rb[t] = r[base + 2 * t + 1]
            }
            return State(rn: rn, rb: rb, s: s)
        }
    }

    /// `logp`: `frames x vocab` CTC log-probabilities (row-major).
    public init(logp: [Float], frames: Int, vocab: Int, blank: Int = 0, eos: Int) {
        precondition(logp.count >= frames * vocab && frames > 0)
        self.logp = logp
        self.frames = frames
        self.vocab = vocab
        self.blank = blank
        self.eos = eos
        var cum = [Float](repeating: 0, count: frames)
        var acc = 0.0
        for t in 0..<frames {
            acc += Double(logp[t * vocab + blank])
            cum[t] = Float(acc)
        }
        blankCumsum = cum
    }

    /// The state of the empty prefix `[sos]` (`state is None` in `_call_fast`).
    public var initialState: State {
        State(rn: [Float](repeating: CTCPrefixScorer.logzero, count: frames), rb: blankCumsum, s: 0)
    }

    @inline(__always)
    static func logaddexp(_ a: Float, _ b: Float) -> Float {
        if a.isInfinite && a == b { return a }
        return max(a, b) + log1p(exp(-abs(a - b)))
    }

    /// `torch.logsumexp` over a few values: max + log(sum(exp(v - max))).
    static func logsumexp(_ v: [Float]) -> Float {
        var m = v[0]
        for x in v.dropFirst() where x > m { m = x }
        if m.isInfinite { m = 0 }
        var sum = 0.0
        for x in v { sum += Double(exp(x - m)) }
        return Float(log(sum)) + m
    }

    /// `torch.logsumexp` of two values (`r_sum`: logzero + x is exactly x).
    @inline(__always)
    static func logsumexp2(_ a: Float, _ b: Float) -> Float {
        var m = max(a, b)
        if m.isInfinite { m = 0 }
        return Float(log(Double(exp(a - m)) + Double(exp(b - m)))) + m
    }

    /// One `_call_fast` call: score `ids[h]` after each hypothesis h.
    /// - Parameters:
    ///   - lastTokens: each hypothesis's last token (`y[:, -1]`).
    ///   - outputLength: the hypotheses' length without sos (`len(y[0]) - 1`).
    ///   - states: each hypothesis's state; nil for the first step (`[sos]`).
    ///   - ids: the pre-beam token ids to score per hypothesis (`scoring_ids`, all the same count).
    public func score(lastTokens: [Int], outputLength: Int, states: [State]?, ids: [[Int]]) -> Step {
        let nbh = lastTokens.count
        precondition(ids.count == nbh && (states?.count ?? nbh) == nbh)
        precondition(outputLength < frames, "a prefix cannot be longer than the input")
        let T = frames
        let start = max(outputLength, 1)
        let logzero = CTCPrefixScorer.logzero
        let snum = ids.first?.count ?? 0
        var r = [Float](repeating: logzero, count: nbh * snum * T * 2)
        var partial: [[Float]] = [], rawPartial: [[Float]] = []
        var eosScore: [Float] = [], eosLogPsi: [Float] = [], otherScore: [Float] = []
        var logPhi = [Float](repeating: 0, count: T)
        var rSum = [Float](repeating: 0, count: T)
        var terms = [Float](repeating: 0, count: max(T - start, 0) + 1)
        for h in 0..<nbh {
            let prev = states?[h] ?? initialState
            for t in 0..<T { rSum[t] = CTCPrefixScorer.logsumexp2(prev.rn[t], prev.rb[t]) }
            // a label repeated right after itself needs a blank in between: use r^b of the prefix
            let lastPos = ids[h].firstIndex(of: lastTokens[h])
            var psiRow = [Float](repeating: 0, count: snum)
            for s in 0..<snum {
                let c = ids[h][s]
                for t in 0..<T { logPhi[t] = s == lastPos ? prev.rb[t] : rSum[t] }
                let base = (h * snum + s) * T * 2
                if outputLength == 0 { r[base] = logp[c] }  // r^n_0 = x_0(c)
                if start < T {
                    for t in start..<T {
                        let rnPrev = r[base + 2 * (t - 1)], rbPrev = r[base + 2 * (t - 1) + 1]
                        r[base + 2 * t] = CTCPrefixScorer.logaddexp(rnPrev, logPhi[t - 1]) + logp[t * vocab + c]
                        r[base + 2 * t + 1] = CTCPrefixScorer.logaddexp(rnPrev, rbPrev) + logp[t * vocab + blank]
                    }
                }
                // log(psi) = logsumexp(log_phi[t-1] + x_t(c) for t in start..<T, r^n_{start-1})
                var k = 0
                if start < T {
                    for t in start..<T {
                        terms[k] = logPhi[t - 1] + logp[t * vocab + c]
                        k += 1
                    }
                }
                terms[k] = r[base + 2 * (start - 1)]
                psiRow[s] = CTCPrefixScorer.logsumexp(Array(terms[0...k]))
            }
            // log_psi[:, eos] = r_sum[end_frame]; log_psi[:, blank] = logzero (after the scatter)
            let eosPsi = rSum[T - 1]
            for s in 0..<snum {
                if ids[h][s] == eos { psiRow[s] = eosPsi }
                if ids[h][s] == blank { psiRow[s] = logzero }
            }
            rawPartial.append(psiRow)
            partial.append(psiRow.map { $0 - prev.s })
            eosLogPsi.append(eosPsi)
            eosScore.append(eosPsi - prev.s)
            otherScore.append(logzero - prev.s)
        }
        return Step(hyps: nbh, ids: ids, partial: partial, eosScore: eosScore, otherScore: otherScore,
                    logPsiPartial: rawPartial, eosLogPsi: eosLogPsi, r: r, frames: T, eos: eos, blank: blank)
    }
}
