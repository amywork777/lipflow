import XCTest
@testable import LipflowKit

/// `BeamSearch.Config.concurrentScorers`: the decoder's and LM's steps on two threads give exactly
/// the sequential result, and an error from either still comes out.
final class ConcurrentScorersTests: XCTestCase {
    func testSameHypothesesAsSequential() throws {
        let V = 5049, eos = V - 1
        for (salt, T, eosAfter) in [(7, 40, 6), (19, 75, 11), (33, 120, 17)] {
            let x = Hashed.ctc(salt: salt + 2, frames: T, vocab: V, path: [100, 200, 300, 400, 500, 600])
            func run(_ concurrent: Bool) throws -> [Hypothesis] {
                var config = BeamSearch.Config(beam: 4)
                config.concurrentScorers = concurrent
                let search = BeamSearch(decoder: HashedModel(salt: salt, vocab: V, eosAfter: eosAfter),
                                        lm: HashedModel(salt: salt + 1, vocab: V, eosAfter: eosAfter + 1),
                                        vocab: V, sos: eos, eos: eos, config: config)
                let hyps = try search.search(ctcLogp: x, frames: T, nbest: 5)
                XCTAssertGreaterThan(search.scorerSeconds, 0, "the steps' wall time is recorded")
                return hyps
            }
            let sequential = try run(false), concurrent = try run(true)
            XCTAssertFalse(sequential.isEmpty)
            XCTAssertEqual(concurrent, sequential, "salt \(salt)")
        }
    }

    func testErrorsPropagate() {
        struct Boom: Error {}
        final class Failing: StepModel {
            let cacheSlices = 1, cacheHeads = 1, cacheDim = 1
            func step(tokens: [Int32], position: Int, cache: KVCache) throws -> StepOutput { throw Boom() }
        }
        let V = 50, eos = V - 1
        let x = [Float](repeating: -4, count: 20 * V)
        for (dec, lm) in [(Failing(), HashedModel(salt: 1, vocab: V, eosAfter: 3)) as (any StepModel, any StepModel),
                          (HashedModel(salt: 1, vocab: V, eosAfter: 3), Failing())] {
            let search = BeamSearch(decoder: dec, lm: lm, vocab: V, sos: eos, eos: eos)
            XCTAssertThrowsError(try search.search(ctcLogp: x, frames: 20)) { XCTAssertTrue($0 is Boom) }
        }
    }

    func testConcurrentlyReturnsBoth() throws {
        let (a, b) = try BeamSearch.concurrently({ (1...1000).reduce(0, +) }, { "b" })
        XCTAssertEqual(a, 500500)
        XCTAssertEqual(b, "b")
    }
}
