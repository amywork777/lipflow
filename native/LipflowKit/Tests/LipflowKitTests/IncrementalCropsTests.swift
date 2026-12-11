import XCTest
@testable import LipflowKit

/// `IncrementalCrops` must give exactly `MouthCrops.make` on the clip so far, after every frame.
final class IncrementalCropsTests: XCTestCase {
    static let bytes = MouthCrops.crop * MouthCrops.crop

    /// A synthetic capture: a textured face region that drifts a little, anchors that jitter and a
    /// mouth that opens and closes, at ~30 fps with uneven frame times.
    struct Capture {
        var times: [Double] = []
        var frames: [GrayFrame] = []
        var anchors: [Anchors?] = []

        static func frame(_ k: Int) -> GrayFrame {
            let w = 150 + k % 4, h = 160 + k % 3
            return GrayFrame(width: w, height: h, pixels: MouthCropsTests.texture(width: w, height: h, seed: k),
                             originX: 95 + k % 3, originY: 52 + k % 5)
        }

        static func anchors(_ k: Int) -> Anchors {
            let x = Double(k)
            let head = SIMD2(3 * sin(0.7 * x), 2 * cos(0.4 * x))
            return Anchors(rightEye: SIMD2(140, 100) + head, leftEye: SIMD2(200, 101) + head,
                           noseBase: SIMD2(170, 141) + head + SIMD2(0, sin(2.3 * x)),
                           mouth: SIMD2(170, 176) + head + SIMD2(cos(1.1 * x), 4 * sin(1.3 * x)))
        }

        /// Frame k at `time`, with a face unless `face` is false.
        mutating func add(_ k: Int, time: Double, face: Bool = true) {
            times.append(time)
            frames.append(Capture.frame(k))
            anchors.append(face ? Capture.anchors(k) : nil)
        }

        func prefix(_ n: Int) -> Capture {
            Capture(times: Array(times.prefix(n)), frames: Array(frames.prefix(n)), anchors: Array(anchors.prefix(n)))
        }

        var oneShot: [UInt8]? { MouthCrops.make(times: times, frames: frames, anchors: anchors) }
    }

    /// Grows `capture` one frame at a time through one IncrementalCrops; every result must equal
    /// the one-shot crops of the same prefix. Returns the IncrementalCrops at the end.
    @discardableResult
    func assertGrowsExactly(_ capture: Capture, file: StaticString = #filePath, line: UInt = #line) -> IncrementalCrops {
        var crops = IncrementalCrops()
        var finalSoFar = 0
        for n in 1...capture.times.count {
            let p = capture.prefix(n)
            let got = crops.update(times: p.times, frames: p.frames, anchors: p.anchors)
            let want = p.oneShot
            XCTAssertEqual(got?.count, want?.count, "frame \(n): crop count", file: file, line: line)
            XCTAssertTrue(got == want, "frame \(n): crops differ from MouthCrops.make", file: file, line: line)
            XCTAssertGreaterThanOrEqual(crops.finalCount, finalSoFar, "final crops never go back", file: file, line: line)
            finalSoFar = crops.finalCount
            if let got { XCTAssertLessThanOrEqual(crops.finalCount * Self.bytes, got.count, file: file, line: line) }
        }
        return crops
    }

    func testGrowingClipWithFacesMissingMidClipAndAtTheEnd() {
        var c = Capture()
        var t = 10.0  // camera timestamps don't start at 0
        for k in 0..<110 {
            t += 1.0 / 30 + 0.004 * sin(2.1 * Double(k))
            if k == 47 { t += 1.0 / 30 }  // a dropped frame: the 25 fps resampling repeats one
            let face = !(k < 3)              // the face is found a moment after the start
                && !(20..<28).contains(k)    // looked away
                && !(k == 33 || k == 34)     // two missed detections
                && k < 98                    // the face is lost for the last 12 frames
            c.add(k, time: t, face: face)
        }
        let crops = assertGrowsExactly(c)
        // Everything up to 6 resampled frames before the last face is final; the rest is the tail.
        let idx = Resample.indices(times: c.times)
        let lastFace = idx.lastIndex { c.anchors[$0] != nil }!
        XCTAssertEqual(crops.finalCount, lastFace - 5)
    }

    /// Frames kept without face tracking (every 2nd or 3rd, see the camera's throttle) have nil
    /// anchors like frames without a face: interpolated, and still exact.
    func testUntrackedFramesAreInterpolatedExactly() {
        var c = Capture()
        for k in 0..<70 {
            let stride = k < 35 ? 2 : 3
            c.add(k, time: 3 + Double(k) / 30, face: k % stride == 0)
        }
        let crops = assertGrowsExactly(c)
        XCTAssertGreaterThan(crops.finalCount, 40)
    }

    func testNoFaceYetGivesNilThenCrops() {
        var c = Capture()
        for k in 0..<30 { c.add(k, time: Double(k) / 30, face: k >= 18) }
        var crops = IncrementalCrops()
        let early = c.prefix(17)
        XCTAssertNil(crops.update(times: early.times, frames: early.frames, anchors: early.anchors))
        XCTAssertEqual(crops.finalCount, 0)
        assertGrowsExactly(c)
    }

    /// `face.final_rois(n, anchors)` on a few cases.
    func testFinalCountMatchesPythonFinalRois() {
        let a = Capture.anchors(0)
        XCTAssertEqual(IncrementalCrops.finalCount(anchors: []), 0)
        XCTAssertEqual(IncrementalCrops.finalCount(anchors: Array(repeating: nil, count: 10)), 0)
        XCTAssertEqual(IncrementalCrops.finalCount(anchors: Array(repeating: a, count: 20)), 14)  // min(19, 19) - 6 + 1
        XCTAssertEqual(IncrementalCrops.finalCount(anchors: Array(repeating: a, count: 5)), 0)
        XCTAssertEqual(IncrementalCrops.finalCount(anchors: Array(repeating: a, count: 7)), 1)
        let lost: [Anchors?] = (0..<20).map { $0 < 10 ? a : nil }
        XCTAssertEqual(IncrementalCrops.finalCount(anchors: lost), 4)  // min(19, 9) - 6 + 1
    }

    /// The one place 25 fps resampling isn't prefix-stable: a grid time just after the last frame
    /// (numpy's arange runs to t[-1] + 1e-9) is clamped to that frame until the next one arrives.
    /// Python's `final_rois` rule alone would keep a crop that depended on it; this must not.
    func testGridTimeJustAfterTheLastFrame() {
        let g30 = Resample.gridTime(30, start: 0)
        var c = Capture()
        for k in 0..<50 { c.add(k, time: k == 36 ? g30 - 5e-10 : Double(k) / 30) }
        let at37 = Array(c.times.prefix(37)), at38 = Array(c.times.prefix(38))
        XCTAssertEqual(Resample.indices(times: at37)[30], 36)  // clamped to the last frame…
        XCTAssertEqual(Resample.indices(times: at38)[30], 37)  // …then moves to the next one
        XCTAssertEqual(Resample.indices(times: at37).count, 31)
        XCTAssertEqual(Resample.settledCount(times: at37), 30)
        XCTAssertEqual(Resample.settledCount(times: at38), Resample.indices(times: at38).count)

        assertGrowsExactly(c)

        // The plain final_rois rule (no settled count) keeps crop 24 at 37 frames, which is wrong
        // at 38: this clip does exercise the case.
        var naive = NaiveCrops()
        var mismatches = 0
        for n in 1...c.times.count {
            let p = c.prefix(n)
            if naive.update(p) != p.oneShot { mismatches += 1 }
        }
        XCTAssertGreaterThan(mismatches, 0)
    }

    /// A clip that isn't the previous one grown (here: other times) is recomputed from scratch.
    func testDifferentClipStartsAgain() {
        var a = Capture(), b = Capture()
        for k in 0..<40 {
            a.add(k, time: Double(k) / 30)
            b.add(k + 7, time: 0.013 + Double(k) / 24)
        }
        var crops = IncrementalCrops()
        XCTAssertTrue(crops.update(times: a.times, frames: a.frames, anchors: a.anchors) == a.oneShot)
        XCTAssertGreaterThan(crops.finalCount, 0)
        XCTAssertTrue(crops.update(times: b.times, frames: b.frames, anchors: b.anchors) == b.oneShot)
    }

    /// Python's `ClipEncoder` crop caching as written: `final_rois` on the full resampled clip.
    struct NaiveCrops {
        var kept: [UInt8] = []
        var final = 0

        mutating func update(_ c: Capture) -> [UInt8]? {
            let idx = Resample.indices(times: c.times)
            let anchors = idx.map { c.anchors[$0] }
            guard let tail = MouthCrops.rois(frames: idx.map { c.frames[$0] }, anchors: anchors, start: final)
            else { return nil }
            let all = Array(kept.prefix(final * IncrementalCropsTests.bytes)) + tail
            let f = IncrementalCrops.finalCount(anchors: anchors)
            if f > final {
                kept = all
                final = f
            }
            return all
        }
    }
}

final class ResamplePrefixTests: XCTestCase {
    /// Whatever frames follow, the settled part of a prefix's resampling is the same in the whole
    /// clip's: uneven frame rates, gaps, and times placed just before grid times.
    func testSettledIndicesArePrefixStable() {
        var rng = SplitMix(7)
        var clampCases = 0
        for _ in 0..<300 {
            let fps = 10 + 50 * rng.unit()
            var t = 1000 * rng.unit()
            let start = t
            var times: [Double] = []
            for _ in 0..<(20 + Int(rng.unit() * 120)) {
                t += (1 / fps) * (0.6 + 0.8 * rng.unit()) + (rng.unit() < 0.05 ? 0.1 : 0)
                if rng.unit() < 0.15 {  // land just before the next grid time
                    let i = Int(((t - start) * Resample.modelFPS).rounded(.up))
                    let g = Resample.gridTime(i, start: start) - 1e-10 * (1 + 8 * rng.unit())
                    if g > (times.last ?? start) { t = g }
                }
                times.append(t)
            }
            let full = Resample.indices(times: times)
            for m in 1...times.count {
                let prefix = Array(times.prefix(m))
                let idx = Resample.indices(times: prefix)
                let settled = Resample.settledCount(times: prefix)
                XCTAssertGreaterThanOrEqual(settled, idx.count - 1)
                XCTAssertLessThanOrEqual(settled, idx.count)
                XCTAssertEqual(Array(idx.prefix(settled)), Array(full.prefix(settled)))
                if settled < idx.count {
                    clampCases += 1
                    if m < times.count { XCTAssertNotEqual(idx[settled], full[settled]) }
                }
            }
        }
        XCTAssertGreaterThan(clampCases, 0, "the generator should hit the clamped grid time")
    }

    func testSettledCountEdgeCases() {
        XCTAssertEqual(Resample.settledCount(times: []), 0)
        XCTAssertEqual(Resample.settledCount(times: [5]), 1)
        XCTAssertEqual(Resample.settledCount(times: [0, 0.2]), 6)  // grid ends exactly on the last frame
    }
}

final class ClipTrackingTests: XCTestCase {
    static let frame = GrayFrame(width: 2, height: 2, pixels: [0, 0, 0, 0])
    static let face = Anchors(rightEye: SIMD2(0, 0), leftEye: SIMD2(10, 0), noseBase: SIMD2(5, 5), mouth: SIMD2(5, 9))

    func testFaceRatioCountsTrackedFramesOnly() {
        let clip = Clip()
        XCTAssertEqual(clip.faceRatio, 0)
        // Vision on every 2nd frame, face found each time: the untracked frames aren't "no face"
        for k in 0..<10 {
            let tracked = k % 2 == 0
            clip.append(time: Double(k) / 30, frame: Self.frame, anchors: tracked ? Self.face : nil,
                        mouthOpen: tracked ? 0.2 : 0, tracked: tracked)
        }
        XCTAssertEqual(clip.count, 10)
        XCTAssertEqual(clip.trackedCount, 5)
        XCTAssertEqual(clip.faceRatio, 1)
        XCTAssertEqual(clip.snapshot().anchors.filter { $0 == nil }.count, 5)
        // a tracked frame without a face does count against it
        clip.append(time: 1, frame: Self.frame, anchors: nil, mouthOpen: 0)
        XCTAssertEqual(clip.faceRatio, 5.0 / 6, accuracy: 1e-12)
    }

    func testEveryFrameTrackedIsTheOldRatio() {
        let clip = Clip()
        for k in 0..<8 {
            clip.append(time: Double(k), frame: Self.frame, anchors: k < 3 ? Self.face : nil, mouthOpen: 0)
        }
        XCTAssertEqual(clip.faceRatio, 3.0 / 8, accuracy: 1e-12)
        XCTAssertEqual(clip.trackedCount, 8)
    }
}

extension SplitMix {
    /// Uniform in [0, 1).
    mutating func unit() -> Double { Double(next() >> 11) / Double(UInt64(1) << 53) }
}
