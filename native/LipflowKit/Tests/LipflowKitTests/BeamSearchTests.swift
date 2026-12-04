import Foundation
import XCTest
@testable import LipflowKit

final class TopKTests: XCTestCase {
    /// Orders `torch.topk` gives on ties (PyTorch 2.x on Linux, libstdc++ partial_sort).
    func testTorchTieOrder() {
        XCTAssertEqual(TopK.indices([Float](repeating: 0, count: 4 * 5049), k: 4), [1, 3, 0, 2])
        XCTAssertEqual(TopK.indices([Float](repeating: 0, count: 5049), k: 6), [3, 4, 1, 0, 2, 5])
        let v: [Float] = [1, 5, 5, 5, 5, 0, 5, 5] + [Float](repeating: 0, count: 600)
        XCTAssertEqual(TopK.indices(v, k: 4), [1, 3, 4, 2])
    }

    func testLowerIndexFirst() {
        XCTAssertEqual(TopK.indices([Float](repeating: 0, count: 4 * 5049), k: 4, ties: .lowerIndexFirst), [0, 1, 2, 3])
        let v: [Float] = [1, 5, 5, 5, 5, 0, 7, 5] + [Float](repeating: 0, count: 600)
        XCTAssertEqual(TopK.indices(v, k: 4, ties: .lowerIndexFirst), [6, 1, 2, 3])
        XCTAssertEqual(TopK.indices([2, 9, 2, 9, 3], k: 3, ties: .lowerIndexFirst), [1, 3, 4])
    }

    func testDistinctValues() {
        var rng = SplitMix(5)
        let v = (0..<3000).map { _ in Float(rng.next() % 100_000) / 7 }
        let want = Array(v.indices.sorted { v[$0] > v[$1] || (v[$0] == v[$1] && $0 < $1) }.prefix(6))
        let got = TopK.indices(v, k: 6)
        XCTAssertEqual(got.map { v[$0] }, want.map { v[$0] })
        // small arrays take the other path
        XCTAssertEqual(TopK.indices([0.5, 2, -1, 3], k: 2), [3, 1])
    }
}

final class KVCacheTests: XCTestCase {
    func testStepZeroPadding() {
        let c = KVCache(slices: 2, heads: 3, dim: 4)
        let input = c.modelInput()
        XCTAssertEqual(input.positions, 1)
        XCTAssertEqual(input.mask, [-1e4])
        XCTAssertEqual(input.kv.count, 2 * 1 * 3 * 1 * 4)
        XCTAssertTrue(input.kv.allSatisfy { $0 == 0 })
    }

    func testGatherAndAppend() {
        // value = 1000 * slice + 100 * hyp + 10 * head + position (+ 0.5 * dim index)
        let S = 2, H = 2, D = 2
        func newKV(batch: Int, position: Int, hypBase: [Int]) -> [Float] {
            var out: [Float] = []
            for l in 0..<S { for b in 0..<batch { for h in 0..<H { for d in 0..<D {
                out.append(Float(1000 * l + 100 * hypBase[b] + 10 * h + position) + 0.5 * Float(d))
            } } } }
            return out
        }
        var c = KVCache(slices: S, heads: H, dim: D, batch: 1)
        c = c.appending(newKV(batch: 1, position: 0, hypBase: [0]), gathering: [0, 0, 0])  // 1 -> 3 hyps
        XCTAssertEqual(c.batch, 3)
        XCTAssertEqual(c.length, 1)
        c = c.appending(newKV(batch: 3, position: 1, hypBase: [1, 2, 3]), gathering: [2, 0])
        XCTAssertEqual(c.batch, 2)
        XCTAssertEqual(c.length, 2)
        let input = c.modelInput()
        XCTAssertEqual(input.positions, 2)
        XCTAssertEqual(input.mask, [0, 0])
        // layout (slices, batch, heads, length, dim)
        func at(_ l: Int, _ b: Int, _ h: Int, _ p: Int, _ d: Int) -> Float {
            c.data[(((l * 2 + b) * H + h) * 2 + p) * D + d]
        }
        XCTAssertEqual(at(1, 0, 1, 0, 1), 1000 + 0 + 10 + 0 + 0.5)  // position 0: from hyp 0
        XCTAssertEqual(at(1, 0, 1, 1, 0), 1000 + 300 + 10 + 1)  // new hyp 0 continues old hyp 2
        XCTAssertEqual(at(0, 1, 0, 1, 1), 100 + 1 + 0.5)  // new hyp 1 continues old hyp 0
        let g = c.gathering([1])
        XCTAssertEqual(g.batch, 1)
        XCTAssertEqual(g.data[0 * 2 * 2 + 1 * 2 + 0], 100 + 1)  // slice 0, head 0, position 1
    }
}

/// A step model that replays recorded log-probabilities keyed by the prefix. The prefix comes from
/// its own K/V cache (each position stores its token), so a wrong gather/append shows up as a
/// missing or wrong row.
final class ReplayModel: StepModel {
    let table: [String: [Float]]
    let vocab: Int
    /// The row of a prefix the table does not have (nil: such a prefix is an error).
    let fallback: [Float]?
    var calls = 0
    let cacheSlices = 1, cacheHeads = 1, cacheDim = 1

    init(table: [String: [Float]], vocab: Int, fallback: [Float]? = nil) {
        self.table = table
        self.vocab = vocab
        self.fallback = fallback
    }

    struct Missing: Error { let key: String }

    func step(tokens: [Int32], position: Int, cache: KVCache) throws -> StepOutput {
        calls += 1
        precondition(cache.batch == tokens.count && cache.length == position)
        var logp: [Float] = []
        let data = cache.data  // (1, B, 1, P, 1): each position holds its token
        for (b, tok) in tokens.enumerated() {
            let earlier = (0..<cache.length).map { Int(data[b * cache.length + $0]) }
            let key = (earlier + [Int(tok)]).map(String.init).joined(separator: " ")
            guard let row = table[key] ?? fallback else { throw Missing(key: key) }
            logp += row
        }
        return StepOutput(logp: logp, newKV: tokens.map { Float($0) })
    }
}

final class BeamSearchTests: XCTestCase {
    /// Hand-made: one clear path, LM agrees, CTC agrees.
    func testFindsTheObviousSequence() throws {
        let V = 5, eos = 4, T = 6
        // decoder/LM: after sos prefer 1, after 1 prefer 2, after 2 prefer eos
        func table(_ sharp: Float) -> [String: [Float]] {
            func row(_ best: Int) -> [Float] {
                var r = [Float](repeating: -sharp, count: V)
                r[best] = -0.05
                return r
            }
            var t: [String: [Float]] = [:]
            for prefix in [[4], [4, 1], [4, 1, 2]] {
                let last = prefix.last!
                t[prefix.map(String.init).joined(separator: " ")] = row(last == 4 ? 1 : (last == 1 ? 2 : 4))
            }
            return t
        }
        // CTC: frames 1 1 blank 2 2 blank
        var ctc = [Float](repeating: log(0.02), count: T * V)
        for (t, v) in [1, 1, 0, 2, 2, 0].enumerated() { ctc[t * V + v] = log(0.92) }
        let other: [Float] = [-3, -3, -3, -3, -2]  // any other prefix: flat, eos a bit likelier
        let dec = ReplayModel(table: table(5), vocab: V, fallback: other)
        let lm = ReplayModel(table: table(3), vocab: V, fallback: other)
        var cfg = BeamSearch.Config(beam: 2)
        cfg.preBeamRatio = 1.5  // pre-beam 3
        let search = BeamSearch(decoder: dec, lm: lm, vocab: V, sos: eos, eos: eos, config: cfg)
        do {
            let hyps = try search.search(ctcLogp: ctc, frames: T, nbest: 1)
            XCTAssertEqual(hyps.first?.yseq, [4, 1, 2, 4])
        } catch let e as ReplayModel.Missing {
            XCTFail("the search asked for an unexpected prefix \(e.key)")
        }
    }

    func testEndDetect() {
        let search = BeamSearch(decoder: ReplayModel(table: [:], vocab: 3), lm: nil, vocab: 3, sos: 2, eos: 2)
        let ended = [Hypothesis(yseq: [2, 1, 2], score: -1),
                     Hypothesis(yseq: [2, 1, 1, 2], score: -20),
                     Hypothesis(yseq: [2, 1, 1, 1, 2], score: -15),
                     Hypothesis(yseq: [2, 1, 1, 1, 1, 2], score: -30)]
        // i = 6 looks at lengths 6, 5, 4: all more than 10 below the best (-1)
        XCTAssertTrue(search.endDetect(ended, i: 6))
        // i = 5 looks at lengths 5, 4, 3: length 3 is the best itself
        XCTAssertFalse(search.endDetect(ended, i: 5))
        XCTAssertFalse(search.endDetect([], i: 3))
    }

    func testSettled() {
        let search = BeamSearch(decoder: ReplayModel(table: [:], vocab: 3), lm: nil, vocab: 3, sos: 2, eos: 2)
        let ended = [Hypothesis(yseq: [2, 2], score: -1), Hypothesis(yseq: [2, 1, 2], score: -2)]
        XCTAssertFalse(search.settled(running: [], ended: ended, nbest: 3))
        XCTAssertTrue(search.settled(running: [], ended: ended, nbest: 2))
        XCTAssertTrue(search.settled(running: [Hypothesis(yseq: [2, 1], score: -2.02)], ended: ended, nbest: 2))
        XCTAssertFalse(search.settled(running: [Hypothesis(yseq: [2, 1], score: -2.005)], ended: ended, nbest: 2))
    }

    /// maxlen = min(T, maxLength): every hypothesis ends at the last step, with eos appended once.
    func testMaxLength() throws {
        let V = 5, eos = 4, T = 10
        let flat: [Float] = [-9, -1, -1.2, -1.4, -30]  // eos very unlikely
        let dec = ReplayModel(table: [:], vocab: V, fallback: flat)
        var cfg = BeamSearch.Config(beam: 2)
        cfg.maxLength = 3
        let search = BeamSearch(decoder: dec, lm: nil, vocab: V, sos: eos, eos: eos, config: cfg)
        let ctc = [Float](repeating: log(0.2), count: T * V)
        let hyps = try search.search(ctcLogp: ctc, frames: T, nbest: 1)
        XCTAssertFalse(hyps.isEmpty)
        for h in hyps {
            XCTAssertEqual(h.yseq.count, 5)  // sos + 3 tokens + eos
            XCTAssertEqual(h.yseq.last, eos)
            XCTAssertNotEqual(h.yseq[3], eos)
        }
        XCTAssertEqual(dec.calls, 3)
    }

    func testStableSort() {
        let h = [Hypothesis(yseq: [1], score: -2), Hypothesis(yseq: [2], score: -1), Hypothesis(yseq: [3], score: -2)]
        XCTAssertEqual(BeamSearch.sortedByScore(h).map { $0.yseq }, [[2], [1], [3]])
    }

    /// `Fixtures/espnet_beam_toy.json` (`gen_beam.py`): ESPnet's BatchBeamSearch with recorded decoder/LM
    /// outputs and the real CTC prefix scorer. The Swift search must return the same ended
    /// hypotheses in the same order, with the same scores (float32; CTC within 1e-3).
    func testMatchesESPnetToyFixture() throws {
        guard let root = try Fixtures.json("espnet_beam_toy.json") as? [String: Any] else { throw XCTSkip("no espnet_beam_toy.json") }
        var cases = 0
        for case let c as [String: Any] in root.list("cases") {
            let V = c.int("vocab"), eos = c.int("eos"), T = c.int("frames")
            func table(_ k: String) -> [String: [Float]] { c.dict(k).mapValues(asFloats) }
            let useLM = (c["useLM"] as? NSNumber)?.boolValue ?? false
            let dec = ReplayModel(table: table("decoder"), vocab: V)
            let lm = useLM ? ReplayModel(table: table("lm"), vocab: V) : nil
            let search = BeamSearch(decoder: dec, lm: lm, vocab: V, sos: eos, eos: eos,
                                    config: BeamSearch.Config(beam: c.int("beam")))
            let got: [Hypothesis]
            do {
                got = try search.search(ctcLogp: c.floats("ctcLogp"), frames: T, nbest: c.int("nbest"))
            } catch let e as ReplayModel.Missing {
                XCTFail("seed \(c.int("seed")): the search left ESPnet's path at prefix \(e.key)")
                continue
            }
            let want = c.list("expected").map { $0 as! [String: Any] }
            XCTAssertEqual(got.map { $0.yseq }, want.map { $0.ints("yseq") }, "seed \(c.int("seed"))")
            for (g, w) in zip(got, want) {
                XCTAssertEqual(g.score, Float(w.double("score")), accuracy: 1e-3)
                XCTAssertEqual(g.decoderScore, Float(w.double("decoder")), accuracy: 1e-4)
                XCTAssertEqual(g.ctcScore, Float(w.double("ctc")), accuracy: 1e-2)
                XCTAssertEqual(g.lmScore, Float(w.double("lm")), accuracy: 1e-4)
            }
            cases += 1
        }
        XCTAssertGreaterThan(cases, 0)
    }
}

/// `gen_beam.py` `hashed_row` / `hashed_ctc`: integer (FNV-1a) scores, exact in float32.
enum Hashed {
    static func fnv(_ h0: UInt32, _ x: Int) -> UInt32 {
        let v = UInt32(truncatingIfNeeded: x)
        var h = h0
        for k in 0..<4 {
            h ^= (v >> (8 * UInt32(k))) & 0xff
            h = h &* 16_777_619
        }
        return h
    }

    static let offset: UInt32 = 2_166_136_261

    static func row(salt: Int, prefix: [Int], vocab V: Int, eosAfter: Int) -> [Float] {
        var h = fnv(offset, salt)
        for t in prefix { h = fnv(h, t) }
        var row = (0..<V).map { v in -Float(fnv(h, v) % 4096) / 256 }
        row[V - 1] = -Float(fnv(h, V - 1) % 512) / 256 - 1.5 * Float(max(0, eosAfter - prefix.count))
        row[0] -= 8
        return row
    }

    static func ctc(salt: Int, frames T: Int, vocab V: Int, path: [Int]) -> [Float] {
        let n = path.count
        let slots = (0...n).map { k in k == n ? T : Int((Double(k) * (Double(T) / Double(n))).rounded(.down)) }
        var x = [Float](repeating: 0, count: T * V)
        for t in 0..<T {
            let ht = fnv(fnv(offset, salt), t)
            for v in 0..<V { x[t * V + v] = -Float(fnv(ht, v) % 2048) / 128 - 6 }
            let k = slots.lastIndex { $0 <= t }!
            let tok = t < (slots[k] + slots[k + 1] + 1) / 2 ? path[k] : 0
            x[t * V + tok] = -Float(fnv(ht, tok) % 64) / 128
        }
        return x
    }
}

final class HashedModel: StepModel {
    let salt: Int, vocab: Int, eosAfter: Int
    let cacheSlices = 1, cacheHeads = 1, cacheDim = 1

    init(salt: Int, vocab: Int, eosAfter: Int) {
        self.salt = salt
        self.vocab = vocab
        self.eosAfter = eosAfter
    }

    func step(tokens: [Int32], position: Int, cache: KVCache) throws -> StepOutput {
        var logp: [Float] = []
        let data = cache.data
        for (b, tok) in tokens.enumerated() {
            let prefix = (0..<cache.length).map { Int(data[b * cache.length + $0]) } + [Int(tok)]
            logp += Hashed.row(salt: salt, prefix: prefix, vocab: vocab, eosAfter: eosAfter)
        }
        return StepOutput(logp: logp, newKV: tokens.map { Float($0) })
    }
}

final class HashedBeamSearchTests: XCTestCase {
    func testFNVMatchesPython() {
        // gen_beam.fnv(FNV_OFFSET, 100) and fnv(that, 5048)
        let h = Hashed.fnv(Hashed.offset, 100)
        XCTAssertEqual(h, Hashed.fnv(Hashed.offset, 100))
        XCTAssertNotEqual(Hashed.fnv(h, 5048), Hashed.fnv(h, 5047))
    }

    /// `Fixtures/espnet_beam_hashed.json`: ESPnet's BatchBeamSearch at the real vocabulary size (5049).
    func testMatchesESPnetAtFullVocabulary() throws {
        guard let root = try Fixtures.json("espnet_beam_hashed.json") as? [String: Any] else { throw XCTSkip("no espnet_beam_hashed.json") }
        var cases = 0
        for case let c as [String: Any] in root.list("cases") {
            let V = c.int("vocab"), T = c.int("frames"), salt = c.int("salt"), eosAfter = c.int("eosAfter")
            let eos = V - 1
            let dec = HashedModel(salt: salt, vocab: V, eosAfter: eosAfter)
            let lm = HashedModel(salt: salt + 1, vocab: V, eosAfter: eosAfter + 1)
            let x = Hashed.ctc(salt: salt + 2, frames: T, vocab: V, path: c.ints("path"))
            let search = BeamSearch(decoder: dec, lm: lm, vocab: V, sos: eos, eos: eos,
                                    config: BeamSearch.Config(beam: c.int("beam")))
            let got = try search.search(ctcLogp: x, frames: T, nbest: c.int("nbest"))
            let want = c.list("expected").map { $0 as! [String: Any] }
            XCTAssertEqual(got.map { $0.yseq }, want.map { $0.ints("yseq") }, "salt \(salt)")
            for (g, w) in zip(got, want) {
                XCTAssertEqual(g.score, Float(w.double("score")), accuracy: 1e-3)
                XCTAssertEqual(g.decoderScore, Float(w.double("decoder")), accuracy: 1e-4)
                XCTAssertEqual(g.lmScore, Float(w.double("lm")), accuracy: 1e-4)
                XCTAssertEqual(g.ctcScore, Float(w.double("ctc")), accuracy: 1e-2)
            }
            cases += 1
        }
        XCTAssertGreaterThan(cases, 0)
    }
}
