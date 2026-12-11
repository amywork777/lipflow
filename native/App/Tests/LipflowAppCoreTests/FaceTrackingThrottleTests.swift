import XCTest
@testable import LipflowAppCore

final class FaceTrackingThrottleTests: XCTestCase {
    func testStrideIsTheFewestFramesPerVisionCallThatFit() {
        let frame = 1.0 / 30  // budget 0.85 * 33.3 ms - other work
        XCTAssertEqual(FaceTrackingThrottle.stride(tracking: 0.012, other: 0.003, interval: frame), 1)
        XCTAssertEqual(FaceTrackingThrottle.stride(tracking: 0.040, other: 0.003, interval: frame), 2)
        XCTAssertEqual(FaceTrackingThrottle.stride(tracking: 0.070, other: 0.003, interval: frame), 3)
        XCTAssertEqual(FaceTrackingThrottle.stride(tracking: 0.200, other: 0.003, interval: frame), 3, "capped")
        // a 15 fps camera has twice the time
        XCTAssertEqual(FaceTrackingThrottle.stride(tracking: 0.040, other: 0.003, interval: 1.0 / 15), 1)
    }

    func testStrideComesDownOnlyWithRoomToSpare() {
        let frame = 1.0 / 30
        // 24 ms fits one frame (budget 25.3 ms), but not with 20% to spare: stay at 2
        XCTAssertEqual(FaceTrackingThrottle.stride(tracking: 0.024, other: 0.003, interval: frame, current: 2), 2)
        XCTAssertEqual(FaceTrackingThrottle.stride(tracking: 0.015, other: 0.003, interval: frame, current: 2), 1)
        // from 3: 45 ms (22.5 ms a frame at 2) stays; 38 ms (19 ms a frame) comes down to 2, not 1
        XCTAssertEqual(FaceTrackingThrottle.stride(tracking: 0.045, other: 0.003, interval: frame, current: 3), 3)
        XCTAssertEqual(FaceTrackingThrottle.stride(tracking: 0.038, other: 0.003, interval: frame, current: 3), 2)
        // going up is immediate
        XCTAssertEqual(FaceTrackingThrottle.stride(tracking: 0.080, other: 0.003, interval: frame, current: 1), 3)
    }

    func testTheFirstVisionCallIsNotAveraged() {
        var t = FaceTrackingThrottle()
        t.record(tracking: 0.6, other: 0.002)  // loading Vision's model
        XCTAssertNil(t.trackingCost)
        XCTAssertEqual(t.stride, 1)
        t.record(tracking: 0.010, other: 0.002)
        XCTAssertEqual(t.trackingCost!, 0.010, accuracy: 1e-12)
    }

    func testANewRecordingTracksItsFirstFrame() {
        var t = FaceTrackingThrottle()
        for k in 0..<4 {
            _ = t.shouldTrack(time: Double(k) / 30, now: Double(k) / 30)
            t.record(tracking: 0.07, other: 0.002)
        }
        XCTAssertEqual(t.stride, 3)
        XCTAssertTrue(t.shouldTrack(time: 0.2, now: 0.2))
        XCTAssertFalse(t.shouldTrack(time: 0.233, now: 0.233))
        t.newRecording()
        XCTAssertTrue(t.shouldTrack(time: 5, now: 5))
    }

    // MARK: the camera's video queue, simulated

    struct Run {
        var tracked: [Bool] = []
        /// Seconds each frame waited for the queue (0: handled as it arrived).
        var waits: [Double] = []
        var throttle = FaceTrackingThrottle()
        var maxUntrackedRun: Int {
            var run = 0, best = 0
            for t in tracked { run = t ? 0 : run + 1; best = max(best, run) }
            return best
        }
    }

    /// Frames every 1/30 s on one serial queue that never drops a frame (as with
    /// `alwaysDiscardsLateVideoFrames = false`): each waits until the previous one is done. Vision
    /// takes `vision(k)` on the frames the throttle picks, the rest of the work `other`.
    static func simulate(frames: Int, vision: (Int) -> Double, other: Double = 0.003,
                         latency: (Int) -> Double = { _ in 0.004 }) -> Run {
        var run = Run()
        var free = 0.0
        for k in 0..<frames {
            let captured = 100 + Double(k) / 30
            let arrives = max(captured + latency(k), free)
            let track = run.throttle.shouldTrack(time: captured, now: arrives)
            let v = track ? vision(k) : 0
            free = arrives + v + other
            run.throttle.record(tracking: track ? v : nil, other: other)
            run.tracked.append(track)
            run.waits.append(arrives - (captured + latency(k)))
        }
        return run
    }

    /// The camera's own delivery latency goes up for good (not a backlog): frames that find the
    /// queue idle aren't late, however long they took to get here.
    func testALastingLatencyChangeIsNotABacklog() {
        let run = Self.simulate(frames: 300, vision: { _ in 0.012 }, latency: { k in k < 100 ? 0.004 : 0.060 })
        XCTAssertTrue(run.tracked.allSatisfy { $0 })
    }

    func testFastVisionTracksEveryFrame() {
        let run = Self.simulate(frames: 300, vision: { _ in 0.012 })
        XCTAssertTrue(run.tracked.allSatisfy { $0 })
        XCTAssertEqual(run.waits.max()!, 0, accuracy: 1e-12)
        XCTAssertEqual(run.throttle.stride, 1)
    }

    /// Vision a bit over a frame (an older Intel Mac): every 2nd frame, and no backlog builds up.
    func testVisionOverAFrameTracksEveryOtherFrame() {
        let run = Self.simulate(frames: 300, vision: { k in k == 0 ? 0.4 : 0.042 })
        XCTAssertEqual(run.throttle.stride, 2)
        let steady = run.tracked.suffix(200)
        XCTAssertEqual(Double(steady.filter { $0 }.count) / Double(steady.count), 0.5, accuracy: 0.05)
        XCTAssertLessThan(run.waits.suffix(200).max()!, 0.02, "at most a short wait after each Vision call")
        XCTAssertLessThan(run.waits.max()!, 0.45, "the slow first call drains")
    }

    /// Vision at ~200 ms (as on the CI VMs): every 3rd frame doesn't fit either, so late frames
    /// skip Vision until the queue catches up. The backlog stays bounded and every frame is kept.
    func testVerySlowVisionCatchesUpInsteadOfFallingBehind() {
        let run = Self.simulate(frames: 600, vision: { _ in 0.2 })
        XCTAssertEqual(run.throttle.stride, 3)
        XCTAssertEqual(run.tracked.count, 600)
        XCTAssertLessThanOrEqual(run.maxUntrackedRun, FaceTrackingThrottle.maxUntracked)
        let steadyWaits = run.waits.suffix(300)
        XCTAssertLessThan(steadyWaits.max()!, 0.25, "never more than about one Vision call behind")
        XCTAssertGreaterThan(run.tracked.filter { $0 }.count, 600 / 9)
    }

    func testVisionGettingFasterGoesBackToEveryFrame() {
        let run = Self.simulate(frames: 400, vision: { k in k < 150 ? 0.045 : 0.010 })
        XCTAssertEqual(run.throttle.stride, 1)
        XCTAssertTrue(run.tracked.suffix(150).allSatisfy { $0 })
    }

    /// A long stall (a 1 s Vision call): the queued frames behind it skip Vision while they
    /// catch up, but never more than `maxUntracked` in a row.
    func testQueuedFramesSkipVisionButNotForever() {
        let run = Self.simulate(frames: 60, vision: { k in k == 0 ? 1.0 : 0.010 })
        XCTAssertEqual((1...20).filter { run.tracked[$0] }, [8, 16])
        XCTAssertLessThan(run.waits.suffix(20).max()!, 0.02, "caught up")
    }
}
