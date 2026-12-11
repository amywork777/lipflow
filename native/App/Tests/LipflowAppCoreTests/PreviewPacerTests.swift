import XCTest
@testable import LipflowAppCore

final class PreviewPacerTests: XCTestCase {
    func testFirstPreviewAtOnceThenEvery045() {
        var p = PreviewPacer()
        XCTAssertTrue(p.begin(at: 10))
        XCTAssertFalse(p.begin(at: 10.5), "one at a time")
        p.finished(cost: 0.1)
        XCTAssertFalse(p.begin(at: 10.42))
        XCTAssertTrue(p.begin(at: 10.44), "a timer tick a hair early still counts")
        p.finished(cost: 0.1)
        XCTAssertEqual(p.interval, 0.45)
    }

    func testSlowModelSpacesPreviewsTwiceItsTime() {
        var p = PreviewPacer()
        XCTAssertTrue(p.begin(at: 0))
        p.finished(cost: 0.6)
        XCTAssertEqual(p.interval, 1.2, accuracy: 1e-12)
        XCTAssertFalse(p.begin(at: 0.9))
        XCTAssertTrue(p.begin(at: 1.2))
        // faster again: back to 0.45
        p.finished(cost: 0.1)
        XCTAssertTrue(p.begin(at: 1.65))
    }

    func testAPreviewThatDidNotRunTheModelKeepsTheLastCost() {
        var p = PreviewPacer()
        XCTAssertTrue(p.begin(at: 0))
        p.finished(cost: 0.5)
        XCTAssertTrue(p.begin(at: 1))
        p.finished(cost: nil)
        XCTAssertEqual(p.lastCost, 0.5)
        XCTAssertFalse(p.begin(at: 1.9))
        XCTAssertTrue(p.begin(at: 2))
    }

    func testNothingStartsAfterRelease() {
        var p = PreviewPacer()
        XCTAssertTrue(p.begin(at: 0))
        p.release()  // let go while a preview runs
        p.finished(cost: 0.2)
        XCTAssertFalse(p.begin(at: 0.5))
        XCTAssertFalse(p.begin(at: 100))
        var q = PreviewPacer()
        q.release()
        XCTAssertFalse(q.begin(at: 0))
    }

    // MARK: the model queue, simulated

    struct Preview { var start: Double, end: Double }

    struct Dictation {
        var previews: [Preview] = []
        /// How long the final read (queued 0.4 s after the release) waits for a running preview.
        var wait = 0.0
        var startedAfterRelease = false
        var hold = 0.0
        var busyShare: Double { previews.reduce(0) { $0 + $1.end - $1.start } / hold }
    }

    /// Hold the key for `hold` seconds with the timer ticking every `tick`; each preview occupies
    /// the serial model queue for `cost(held)` seconds and its completion reaches the main thread
    /// at the next tick. The final read is queued 0.4 s after the release and waits for whatever
    /// preview is still running. `paced`: PreviewPacer; else the old rule (every 0.45 s tick
    /// unless one is busy).
    static func simulate(hold: Double, cost: (Double) -> Double, paced: Bool) -> Dictation {
        let tick = paced ? 0.05 : ClipCheck.previewEvery
        var pacer = PreviewPacer()
        var d = Dictation(hold: hold)
        var running: Preview?
        var t = tick
        while t < hold {
            if let r = running, r.end <= t {
                running = nil
                pacer.finished(cost: r.end - r.start)
            }
            if paced ? pacer.begin(at: t) : running == nil {
                let begins = max(t, d.previews.last?.end ?? 0)
                d.startedAfterRelease = d.startedAfterRelease || begins >= hold
                let p = Preview(start: begins, end: begins + cost(t))
                d.previews.append(p)
                running = p
            }
            t += tick
        }
        pacer.release()
        XCTAssertFalse(pacer.begin(at: hold + 0.1))
        d.wait = max(0, (d.previews.last?.end ?? 0) - (hold + ClipCheck.tailSeconds))
        return d
    }

    static func releases() -> [Double] { stride(from: 2.0, to: 20.0, by: 0.037).map { $0 } }

    /// An encoder whose time grows with the clip, as on a slow Mac: 0.3 s at 1 s, 1.25 s at 20 s.
    func testPreviewsLeaveTheModelQueueFreeAsLongAsTheyTook() {
        let cost = { (held: Double) in 0.25 + 0.05 * held }
        var paced: [Dictation] = [], fixed: [Dictation] = []
        for hold in Self.releases() {
            paced.append(Self.simulate(hold: hold, cost: cost, paced: true))
            fixed.append(Self.simulate(hold: hold, cost: cost, paced: false))
        }
        for d in paced {
            XCTAssertFalse(d.startedAfterRelease)
            for (a, b) in zip(d.previews, d.previews.dropFirst()) {
                XCTAssertGreaterThanOrEqual(b.start - a.end, (a.end - a.start) - PreviewPacer.slack - 1e-9,
                                            "idle after each preview")
                XCTAssertGreaterThanOrEqual(b.start - a.start, ClipCheck.previewEvery - PreviewPacer.slack)
            }
            // A preview running at the release holds the final read up by at most its cost − 0.4 s.
            XCTAssertLessThanOrEqual(d.wait, max(0, cost(d.hold) - ClipCheck.tailSeconds))
        }
        func mean(_ ds: [Dictation], _ f: (Dictation) -> Double) -> Double { ds.map(f).reduce(0, +) / Double(ds.count) }
        let pacedWait = mean(paced, \.wait), fixedWait = mean(fixed, \.wait)
        let pacedBusy = mean(paced, \.busyShare), fixedBusy = mean(fixed, \.busyShare)
        XCTAssertLessThan(pacedBusy, 0.6)
        XCTAssertGreaterThan(fixedBusy, pacedBusy + 0.1)
        XCTAssertLessThan(pacedWait, fixedWait * 0.75)
        print(String(format: "previews' share of the model queue %.2f (was %.2f); final read wait behind one: mean %.3f s (was %.3f)",
                     pacedBusy, fixedBusy, pacedWait, fixedWait))
    }

    /// An encoder faster than the 0.4 s tail: the final read never waits, and previews keep the
    /// 0.45 s cadence.
    func testFastModelKeepsTheCadenceAndNeverDelaysTheFinalRead() {
        for hold in Self.releases() {
            XCTAssertEqual(Self.simulate(hold: hold, cost: { held in 0.15 + 0.01 * held }, paced: true).wait, 0)
        }
        let d = Self.simulate(hold: 9.0, cost: { _ in 0.15 }, paced: true)
        XCTAssertGreaterThanOrEqual(d.previews.count, 18)  // every 0.45-0.5 s over 9 s
    }
}
