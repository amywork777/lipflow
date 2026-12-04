import Foundation
import XCTest
@testable import LipflowKit

final class CTCPrefixScorerTests: XCTestCase {
    /// Random T x V log-probabilities (deterministic).
    static func randomLogp(frames: Int, vocab: Int, seed: UInt64) -> [Float] {
        var rng = SplitMix(seed)
        var out: [Float] = []
        for _ in 0..<frames {
            let logits = (0..<vocab).map { _ in Double(rng.next() % 1000) / 250 }
            let lse = log(logits.map { exp($0) }.reduce(0, +))
            out += logits.map { Float($0 - lse) }
        }
        return out
    }

    /// The probability that a path's collapsed output starts with `prefix` (or equals it, `exact`),
    /// by enumerating all V^T paths.
    static func bruteForce(_ logp: [Float], frames T: Int, vocab V: Int, prefix: [Int], exact: Bool) -> Double {
        var total = 0.0
        var path = [Int](repeating: 0, count: T)
        func collapse(_ p: [Int]) -> [Int] { CTCGreedy.collapse(p, blank: 0) }
        func rec(_ t: Int, _ prob: Double) {
            if t == T {
                let out = collapse(path)
                if exact ? out == prefix : (out.count >= prefix.count && Array(out.prefix(prefix.count)) == prefix) {
                    total += prob
                }
                return
            }
            for v in 0..<V {
                path[t] = v
                rec(t + 1, prob * exp(Double(logp[t * V + v])))
            }
        }
        rec(0, 1)
        return total
    }

    /// Prefix scores against a brute-force sum over every alignment, including a repeated label
    /// and eos (the probability of the exact prefix).
    func testAgainstBruteForce() {
        let T = 6, V = 4, eos = 3
        let logp = Self.randomLogp(frames: T, vocab: V, seed: 11)
        let ctc = CTCPrefixScorer(logp: logp, frames: T, vocab: V, blank: 0, eos: eos)
        // step 0: [sos] -> score 1, 2, eos
        let s0 = ctc.score(lastTokens: [eos], outputLength: 0, states: nil, ids: [[1, 2, eos]])
        for (k, c) in [1, 2].enumerated() {
            let want = log(Self.bruteForce(logp, frames: T, vocab: V, prefix: [c], exact: false))
            XCTAssertEqual(Double(s0.partial[0][k]), want, accuracy: 1e-4)
        }
        let pEmpty = log(Self.bruteForce(logp, frames: T, vocab: V, prefix: [], exact: true))
        XCTAssertEqual(Double(s0.eosScore[0]), pEmpty, accuracy: 1e-4)
        XCTAssertEqual(Double(s0.partial[0][2]), pEmpty, accuracy: 1e-4)
        XCTAssertEqual(s0.otherScore[0], CTCPrefixScorer.logzero)

        // step 1: [sos, 1] -> score 1 (repeat), 2; scores are relative to log psi([1])
        let st = s0.state(hyp: 0, token: 1)
        let psi1 = log(Self.bruteForce(logp, frames: T, vocab: V, prefix: [1], exact: false))
        XCTAssertEqual(Double(st.s), psi1, accuracy: 1e-4)
        let s1 = ctc.score(lastTokens: [1], outputLength: 1, states: [st], ids: [[1, 2]])
        for (k, c) in [1, 2].enumerated() {
            let want = log(Self.bruteForce(logp, frames: T, vocab: V, prefix: [1, c], exact: false)) - psi1
            XCTAssertEqual(Double(s1.partial[0][k]), want, accuracy: 1e-4)
        }
        let eosWant = log(Self.bruteForce(logp, frames: T, vocab: V, prefix: [1], exact: true)) - psi1
        XCTAssertEqual(Double(s1.eosScore[0]), eosWant, accuracy: 1e-4)

        // step 2 from [sos, 1, 1]
        let st2 = s1.state(hyp: 0, token: 1)
        let psi11 = log(Self.bruteForce(logp, frames: T, vocab: V, prefix: [1, 1], exact: false))
        XCTAssertEqual(Double(st2.s), psi11, accuracy: 1e-4)
        let s2 = ctc.score(lastTokens: [1], outputLength: 2, states: [st2], ids: [[2, 1]])
        let want2 = log(Self.bruteForce(logp, frames: T, vocab: V, prefix: [1, 1, 2], exact: false)) - psi11
        XCTAssertEqual(Double(s2.partial[0][0]), want2, accuracy: 1e-4)
    }

    func testRowLayout() {
        let T = 4, V = 6, eos = 5
        let ctc = CTCPrefixScorer(logp: Self.randomLogp(frames: T, vocab: V, seed: 3), frames: T, vocab: V, eos: eos)
        let s = ctc.score(lastTokens: [eos, eos], outputLength: 0, states: nil, ids: [[2, 0, 4], [1, 3, 5]])
        let r0 = s.row(0, vocab: V), r1 = s.row(1, vocab: V)
        XCTAssertEqual(r0[0], CTCPrefixScorer.logzero)  // blank, even when scored
        XCTAssertEqual(r0[1], CTCPrefixScorer.logzero)  // not scored
        XCTAssertEqual(r0[2], s.partial[0][0])
        XCTAssertEqual(r0[eos], s.eosScore[0])  // eos is scored even outside the ids
        XCTAssertEqual(r1[eos], s.eosScore[1])
        XCTAssertEqual(r1[3], s.partial[1][1])
    }

    /// `Fixtures/espnet_ctc_prefix.json` (`gen_ctc.py`): the repo's `CTCPrefixScoreTH` over several steps.
    func testMatchesPythonFixture() throws {
        guard let root = try Fixtures.json("espnet_ctc_prefix.json") as? [String: Any] else { throw XCTSkip("no espnet_ctc_prefix.json") }
        var compared = 0
        var worst: Float = 0
        for case let c as [String: Any] in root.list("cases") {
            let T = c.int("frames"), V = c.int("vocab"), eos = c.int("eos")
            let ctc = CTCPrefixScorer(logp: c.floats("logp"), frames: T, vocab: V, blank: c.int("blank"), eos: eos)
            var states: [CTCPrefixScorer.State]?
            for (i, stepAny) in c.list("steps").enumerated() {
                let step = stepAny as! [String: Any]
                let yseqs = step.list("yseqs").map(asInts)
                let ids = step.list("ids").map(asInts)
                let out = ctc.score(lastTokens: yseqs.map { $0.last! }, outputLength: yseqs[0].count - 1,
                                    states: states, ids: ids)
                XCTAssertEqual(yseqs[0].count - 1, i)
                for (h, rowAny) in step.list("scores").enumerated() {
                    let want = asFloats(rowAny), got = out.row(h, vocab: V)
                    for v in 0..<V {
                        let tol: Float = abs(want[v]) > 1e9 ? 2048 : 1e-3  // logzero - s_prev rounds to 1024s
                        XCTAssertEqual(got[v], want[v], accuracy: tol, "case T=\(T) step \(i) hyp \(h) token \(v)")
                        if abs(want[v]) < 1e9 { worst = max(worst, abs(got[v] - want[v])) }
                        compared += 1
                    }
                }
                states = step.list("select").map { p in let hp = asInts(p); return out.state(hyp: hp[0], token: hp[1]) }
            }
        }
        XCTAssertGreaterThan(compared, 0)
        print("CTC prefix scores: \(compared) compared, max |diff| \(worst)")
    }
}

/// A small deterministic generator for test data.
struct SplitMix {
    var state: UInt64
    init(_ seed: UInt64) { state = seed }
    mutating func next() -> UInt64 {
        state &+= 0x9e37_79b9_7f4a_7c15
        var z = state
        z = (z ^ (z >> 30)) &* 0xbf58_476d_1ce4_e5b9
        z = (z ^ (z >> 27)) &* 0x94d0_49bb_1331_11eb
        return z ^ (z >> 31)
    }
}
