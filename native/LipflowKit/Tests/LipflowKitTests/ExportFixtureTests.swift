import Foundation
import XCTest
@testable import LipflowKit

/// The fixtures `native/export/fixtures.py` writes from `native/export/reference.py` (the spec the
/// Swift port follows): ctc_prefix.json and beam_toy.json. Skipped when absent.
final class ExportFixtureTests: XCTestCase {
    /// Nested JSON lists -> flat floats.
    func flat(_ v: Any?) -> [Float] {
        guard let list = v as? [Any] else { return [] }
        var out: [Float] = []
        for x in list {
            if let n = x as? NSNumber { out.append(Float(n.doubleValue)) } else { out += flat(x) }
        }
        return out
    }

    func close(_ a: Float, _ b: Float) -> Bool {
        if abs(b) > 1e9 { return abs(a - b) <= 4096 }  // LOGZERO - s: float32 spacing is 1024
        return abs(a - b) <= 1e-3
    }

    /// CTC prefix scores and forward variables within 1e-3 (DESIGN.md).
    func testCTCPrefixFixture() throws {
        guard let root = try Fixtures.json("ctc_prefix.json") as? [String: Any] else {
            throw XCTSkip("no ctc_prefix.json (native/export/fixtures.py)")
        }
        let T = root.int("T"), V = root.int("V"), eos = root.int("eos")
        let ctc = CTCPrefixScorer(logp: flat(root["logp"]), frames: T, vocab: V, blank: root.int("blank"), eos: eos)
        // the initial state
        let r0 = flat(root.dict("initial")["r"])
        let initial = ctc.initialState
        for t in 0..<T {
            XCTAssertTrue(close(initial.rn[t], r0[2 * t]) && close(initial.rb[t], r0[2 * t + 1]), "initial r at \(t)")
        }
        var prev: CTCPrefixScorer.Step?
        var compared = 0
        for case let step as [String: Any] in root.list("steps") {
            let prefixes = step.list("prefixes").map { $0 as! [String: Any] }
            let ids = step.list("ids").map(asInts)
            let states: [CTCPrefixScorer.State]? = prefixes.contains { $0["from"] is [Any] }
                ? prefixes.map { p in
                    let f = asInts(p["from"]!)
                    return prev!.state(hyp: f[0], token: f[1])
                }
                : nil
            let out = ctc.score(lastTokens: prefixes.map { p in p.ints("yseq").last! }, outputLength: step.int("out_len"),
                                states: states, ids: ids)
            let delta = flat(step["delta"]), r = flat(step["r"])
            let S = ids[0].count
            for h in 0..<prefixes.count {
                let row = out.row(h, vocab: V)
                for v in 0..<V {
                    XCTAssertTrue(close(row[v], delta[h * V + v]), "step \(step.int("out_len")) prefix \(h) token \(v): \(row[v]) vs \(delta[h * V + v])")
                    compared += 1
                }
                for s in 0..<S {
                    let st = out.state(hyp: h, token: ids[h][s])
                    for t in 0..<T {
                        let k = ((h * S + s) * T + t) * 2
                        XCTAssertTrue(close(st.rn[t], r[k]) && close(st.rb[t], r[k + 1]),
                                      "r of prefix \(h) + \(ids[h][s]) at \(t): (\(st.rn[t]), \(st.rb[t])) vs (\(r[k]), \(r[k + 1]))")
                    }
                }
            }
            prev = out
        }
        XCTAssertGreaterThan(compared, 0)
    }

    /// The toy step functions of fixtures.py over (2, B, 1, P, 1) caches: [token fed, its position].
    final class ToyDecoder: StepModel {
        let tok: [Float], hist: [Float], V: Int
        let cacheSlices = 2, cacheHeads = 1, cacheDim = 1
        init(tok: [Float], hist: [Float], V: Int) { self.tok = tok; self.hist = hist; self.V = V }
        func step(tokens: [Int32], position: Int, cache: KVCache) throws -> StepOutput {
            let (kv, P, mask) = cache.modelInput()
            let B = tokens.count
            var logp: [Float] = [], newKV = [Float](repeating: 0, count: 2 * B)
            for b in 0..<B {
                var sum: Float = 0
                for k in 0..<P where mask[k] == 0 { sum += kv[(0 * B + b) * P + k] }
                let s = Int(sum) % V, t = Int(tokens[b])
                for v in 0..<V { logp.append(tok[t * V + v] + hist[s * V + v]) }
                newKV[b] = Float(t)
                newKV[B + b] = Float(position)
            }
            return StepOutput(logp: logp, newKV: newKV)
        }
    }

    final class ToyLM: StepModel {
        let tok: [Float], prev: [Float], V: Int
        let cacheSlices = 2, cacheHeads = 1, cacheDim = 1
        init(tok: [Float], prev: [Float], V: Int) { self.tok = tok; self.prev = prev; self.V = V }
        func step(tokens: [Int32], position: Int, cache: KVCache) throws -> StepOutput {
            let (kv, P, mask) = cache.modelInput()
            let B = tokens.count
            var logp: [Float] = [], newKV = [Float](repeating: 0, count: 2 * B)
            for b in 0..<B {
                let p = mask[P - 1] == 0 ? Int(kv[(0 * B + b) * P + P - 1]) : 0
                let t = Int(tokens[b])
                for v in 0..<V { logp.append(tok[t * V + v] + prev[p * V + v]) }
                newKV[b] = Float(t)
            }
            return StepOutput(logp: logp, newKV: newKV)
        }
    }

    /// The whole beam search against reference.py: the same ended hypotheses, in the same order.
    func testBeamToyFixture() throws {
        guard let root = try Fixtures.json("beam_toy.json") as? [String: Any] else {
            throw XCTSkip("no beam_toy.json (native/export/fixtures.py)")
        }
        for ties in [TopK.TieOrder.torch, .lowerIndexFirst] {  // the fixture has no ties: both agree
            try runBeamToy(root, ties: ties)
        }
    }

    func runBeamToy(_ root: [String: Any], ties: TopK.TieOrder) throws {
        let T = root.int("T"), V = root.int("V")
        let dec = ToyDecoder(tok: flat(root["dec_tok"]), hist: flat(root["dec_hist"]), V: V)
        let lm = ToyLM(tok: flat(root["lm_tok"]), prev: flat(root["lm_prev"]), V: V)
        var config = BeamSearch.Config(beam: root.int("beam"))
        config.ties = ties
        let w = root.dict("weights")
        if let d = w["decoder"] as? NSNumber { config.decoderWeight = d.floatValue }
        if let c = w["ctc"] as? NSNumber { config.ctcWeight = c.floatValue }
        if let l = w["lm"] as? NSNumber { config.lmWeight = l.floatValue }
        XCTAssertEqual(config.preBeam, root.int("pre_beam"))
        let search = BeamSearch(decoder: dec, lm: lm, vocab: V, sos: V - 1, eos: V - 1, config: config)
        let got = try search.search(ctcLogp: flat(root["ctc_logp"]), frames: T, nbest: root.int("nbest"))
        let want = root.list("hyps").map { $0 as! [String: Any] }
        XCTAssertEqual(got.map { $0.yseq }, want.map { $0.ints("yseq") })
        for (g, h) in zip(got, want) { XCTAssertEqual(g.score, Float(h.double("score")), accuracy: 1e-3) }
        let tokens = Tokens((root["tokens"] as? [Any] ?? []).map { $0 as! String })
        var texts: [String] = []
        for h in got.prefix(root.int("nbest")) {
            let t = tokens.text(for: h.yseq)
            if !texts.contains(t) { texts.append(t) }
        }
        XCTAssertEqual(texts, (root["texts"] as? [Any] ?? []).map { $0 as! String })
    }
}
