import XCTest
@testable import LipflowKit

final class AlignmentTests: XCTestCase {
    func testOpenCVRNGSubsets() {
        // cv::RNG(-1) draws for 4 points, 13 iterations (checked against cv2 4.11 in Python)
        let s = SimilarityFit.lmedsSubsets(count: 4)
        XCTAssertEqual(s.count, 13)
        XCTAssertEqual(s.map { [$0.0, $0.1] },
                       [[1, 0], [0, 1], [3, 0], [1, 0], [1, 2], [1, 2], [2, 1], [2, 3], [2, 0], [2, 0], [0, 3], [3, 0], [1, 0]])
        XCTAssertEqual(SimilarityFit.ransacUpdateNumIters(p: 0.99, ep: 0.45, modelPoints: 2, maxIters: 2000), 13)
    }

    func testTwoPointModelIsExact() {
        let m = SimilarityFit.twoPointModel([10, 20], [30, 25], [0, 0], [40, 10])
        let p0 = m.apply([10, 20]), p1 = m.apply([30, 25])
        XCTAssertEqual(p0.x, 0, accuracy: 1e-9)
        XCTAssertEqual(p0.y, 0, accuracy: 1e-9)
        XCTAssertEqual(p1.x, 40, accuracy: 1e-9)
        XCTAssertEqual(p1.y, 10, accuracy: 1e-9)
        XCTAssertEqual(m.m[0], m.m[4])
        XCTAssertEqual(m.m[1], -m.m[3])
    }

    func testLMEDSRecoversASimilarityAndRejectsAnOutlier() {
        let ref = MouthCrops.stableReference
        let truth = Affine2D(a: 0.8, b: 0.3, tx: 12, ty: -7)
        // from = truth^-1(ref): points that map onto the reference exactly
        let det = 0.8 * 0.8 + 0.3 * 0.3
        var from = ref.map { r -> SIMD2<Float> in
            let x = Double(r.x) - 12, y = Double(r.y) + 7
            return SIMD2(Float((0.8 * x + 0.3 * y) / det), Float((-0.3 * x + 0.8 * y) / det))
        }
        let fit = SimilarityFit.lmeds(from: from, to: ref)!
        for k in 0..<6 { XCTAssertEqual(fit.m[k], truth.m[k], accuracy: 1e-4) }
        // move the nose far away: it is an outlier, and the other three still give the same fit
        from[2] += SIMD2(40, -25)
        let robust = SimilarityFit.lmeds(from: from, to: ref)!
        for k in 0..<6 { XCTAssertEqual(robust.m[k], truth.m[k], accuracy: 1e-3) }
        // plain least squares is pulled away by it
        let ls = SimilarityFit.leastSquares(from: from, to: ref)!
        XCTAssertGreaterThan(abs(ls.m[2] - truth.m[2]), 1)
    }

    func testLeastSquaresDegenerate() {
        let p = [SIMD2<Float>](repeating: [5, 5], count: 4)
        XCTAssertNil(SimilarityFit.leastSquares(from: p, to: MouthCrops.stableReference))
        XCTAssertNil(SimilarityFit.lmeds(from: p, to: MouthCrops.stableReference))
    }

    func testMedianUsesNthElementPosition() {
        XCTAssertEqual(SimilarityFit.median([4, 1, 3, 2]), 3)  // index count/2 of the sorted errors
        XCTAssertEqual(SimilarityFit.median([0, .nan, 0, 1]), 1)  // NaN sorts last (as int bits)
    }

    func testStableReferenceMatchesMeanFace() {
        // face.STABLE_REFERENCE (float64) rounded to float32
        let ref64: [[Double]] = [[102.0739430570659, 94.27230352389712], [156.3613054162131, 93.57815605186966],
                                 [129.00373787023733, 135.90343028603127], [129.31337322587925, 157.82299634918854]]
        for (p, q) in zip(MouthCrops.stableReference, ref64) {
            XCTAssertEqual(p.x, Float(q[0]))
            XCTAssertEqual(p.y, Float(q[1]))
        }
    }
}

final class WarpTests: XCTestCase {
    func image(_ w: Int, _ h: Int) -> GrayFrame {
        let pixels: [UInt8] = (0..<(w * h)).map { (i: Int) -> UInt8 in UInt8(truncatingIfNeeded: i * 7 + (i / w) * 3) }
        return GrayFrame(width: w, height: h, pixels: pixels)
    }

    func testIdentityAndIntegerShift() {
        let src = image(40, 30)
        let id = Warp.affineLinear(src, Affine2D(a: 1, b: 0, tx: 0, ty: 0), x0: 0, y0: 0, width: 40, height: 30)
        XCTAssertEqual(id, src.pixels)
        // shift by (+3, +2): dst(x, y) = src(x - 3, y - 2), black outside
        let sh = Warp.affineLinear(src, Affine2D(a: 1, b: 0, tx: 3, ty: 2), x0: 0, y0: 0, width: 10, height: 10)
        XCTAssertEqual(sh[0], 0)
        XCTAssertEqual(sh[2 * 10 + 3], src.pixels[0])
        XCTAssertEqual(sh[5 * 10 + 7], src.pixels[3 * 40 + 4])
    }

    func testHalfPixelBilinear() {
        let src = GrayFrame(width: 2, height: 1, pixels: [10, 21])
        // dst x = src x - 0.5 -> dst(0) samples src(0.5) = 15.5 -> rounds (fixed point) to 16
        let out = Warp.affineLinear(src, Affine2D(a: 1, b: 0, tx: -0.5, ty: 0), x0: 0, y0: 0, width: 1, height: 1)
        XCTAssertEqual(out, [16])
    }

    func testWindowEqualsCropOfFullWarp() {
        let src = image(120, 90)
        let tf = Affine2D(a: 1.3, b: 0.2, tx: 20.25, ty: -5.7)
        let full = Warp.affineLinear(src, tf, x0: 0, y0: 0, width: 256, height: 256)
        let win = Warp.affineLinear(src, tf, x0: 30, y0: 44, width: 96, height: 96)
        for y in 0..<96 { for x in 0..<96 { XCTAssertEqual(win[y * 96 + x], full[(y + 44) * 256 + x + 30]) } }
    }
}

final class MouthCropsTests: XCTestCase {
    /// `gen_crops.py` `texture`: two triangle waves, integer arithmetic.
    static func texture(width w: Int, height h: Int, seed: Int) -> [UInt8] {
        func mod(_ a: Int, _ n: Int) -> Int { ((a % n) + n) % n }
        var out = [UInt8](repeating: 0, count: w * h)
        for y in 0..<h {
            for x in 0..<w {
                let a = abs(mod(x + 2 * y + 3 * seed, 64) - 32) * 510 / 64
                let b = abs(mod(3 * x - y + 5 * seed, 90) - 45) * 510 / 90
                out[y * w + x] = UInt8((a + b) / 2)
            }
        }
        return out
    }

    func testInterpolate() {
        let a: [SIMD2<Float>] = [[0, 0], [10, 0], [5, 5], [5, 10]]
        let b = a.map { $0 + SIMD2<Float>(4, 8) }
        let out = MouthCrops.interpolate([nil, a, nil, nil, nil, b, nil])!
        XCTAssertEqual(out[0], a)
        XCTAssertEqual(out[3][0], SIMD2<Float>(2, 4))
        XCTAssertEqual(out[6], b)
        XCTAssertNil(MouthCrops.interpolate([nil, nil]))
    }

    func testSmoothingWindowAndRecentring() {
        let lms: [[SIMD2<Float>]] = (0..<20).map { (i: Int) -> [SIMD2<Float>] in
            let x = Float(i), my = Float(i % 2) * 4
            return [SIMD2(x, 0), SIMD2(x + 10, 0), SIMD2(x + 5, 5), SIMD2(x + 5, my)]
        }
        // the centroid of frame i is kept
        for i in [0, 3, 10, 19] {
            let s = MouthCrops.smoothed(lms, i: i)
            let c = MouthCrops.centroid(s), ci = MouthCrops.centroid(lms[i])
            XCTAssertEqual(c.x, ci.x, accuracy: 1e-4)
            XCTAssertEqual(c.y, ci.y, accuracy: 1e-4)
        }
        // the edges are not smoothed (m = 0)
        XCTAssertEqual(MouthCrops.smoothed(lms, i: 0), lms[0])
        // frame 10 averages 4..16: the mouth y (0 or 4) averages to 4 * 6/13, then is re-centred
        let s10 = MouthCrops.smoothed(lms, i: 10)
        XCTAssertEqual(s10[3].y - s10[0].y, 4 * 6 / 13, accuracy: 1e-4)
    }

    func testNoFaceGivesNil() {
        let f = GrayFrame(width: 4, height: 4, pixels: [UInt8](repeating: 0, count: 16))
        XCTAssertNil(MouthCrops.rois(frames: [f, f], anchors: [nil, nil]))
        XCTAssertNil(MouthCrops.make(times: [0, 0.04], frames: [f, f], anchors: [nil, nil]))
    }

    /// Crops match `lipflow.face.mouth_rois` within +-1 grey level (`Fixtures/gen_crops.py`).
    func testMatchesPythonMouthRois() throws {
        guard let root = try Fixtures.json("crops.json") as? [String: Any] else { throw XCTSkip("no crops.json") }
        var compared = 0, maxDiff = 0, differing = 0
        for case let c as [String: Any] in root.list("cases") {
            let frames: [GrayFrame] = c.list("frames").map { f in
                let f = f as! [String: Any]
                let w = f.int("width"), h = f.int("height")
                return GrayFrame(width: w, height: h, pixels: Self.texture(width: w, height: h, seed: f.int("seed")),
                                 originX: f.int("originX"), originY: f.int("originY"))
            }
            let anchors: [Anchors?] = c.list("anchors").map { a in
                guard let pts = a as? [Any] else { return nil }
                return Anchors(pts.map { p in let q = asFloats(p); return SIMD2(Double(q[0]), Double(q[1])) })
            }
            let crops: [UInt8]?
            if let t = c["times"] as? [Any] {
                crops = MouthCrops.make(times: t.map { ($0 as! NSNumber).doubleValue }, frames: frames, anchors: anchors)
            } else {
                crops = MouthCrops.rois(frames: frames, anchors: anchors, start: c.int("start"), stop: c.int("stop"))
            }
            let expected = try Fixtures.bytes(c["crops"] as! String)
            XCTAssertEqual(crops?.count, expected.count, "\(c["name"]!)")
            guard let crops, crops.count == expected.count else { continue }
            for (a, b) in zip(crops, expected) {
                let d = abs(Int(a) - Int(b))
                maxDiff = max(maxDiff, d)
                if d > 0 { differing += 1 }
            }
            compared += expected.count
        }
        XCTAssertGreaterThan(compared, 0)
        XCTAssertLessThanOrEqual(maxDiff, 1, "crops differ from face.mouth_rois by up to \(maxDiff) grey levels")
        print("mouth crops: \(compared) pixels compared, \(differing) differ (max \(maxDiff))")
    }
}

final class FrameTests: XCTestCase {
    func testGrayMatchesOpenCV() {
        // cv2.cvtColor(BGR2GRAY) of these BGR pixels (OpenCV 4.11)
        let bgr: [(UInt8, UInt8, UInt8)] = [(0, 0, 0), (255, 255, 255), (10, 200, 30), (255, 0, 0), (0, 0, 255),
                                            (17, 99, 201), (128, 128, 127)]
        XCTAssertEqual(bgr.map { Gray.fromBGR(b: $0.0, g: $0.1, r: $0.2) }, [0, 255, 128, 29, 76, 120, 128])
    }

    func testFaceBoxMatchesFaceCrop() {
        // camera.face_crop on a 320x240 frame with these landmarks: box (49, 20, 230, 201)
        let box = FaceBox.around(points: [[100.7, 50.2], [180.1, 170.9], [140, 60]].map { SIMD2<Double>($0[0], $0[1]) },
                                 imageWidth: 320, imageHeight: 240)
        // the Python points are float32: 100.7 -> 100.69999695, which does not change the box
        XCTAssertEqual(box, FaceBox(x0: 49, y0: 20, x1: 230, y1: 201))
        XCTAssertNil(FaceBox.around(points: [], imageWidth: 10, imageHeight: 10))
    }

    func testCropping() {
        let w = 6, h = 4
        let full = (0..<(w * h)).map { UInt8($0) }
        let f = full.withUnsafeBufferPointer {
            GrayFrame(cropping: $0, width: w, height: h, bytesPerRow: w, box: FaceBox(x0: 2, y0: 1, x1: 9, y1: 3))
        }
        XCTAssertEqual(f.width, 4)
        XCTAssertEqual(f.height, 2)
        XCTAssertEqual(f.originX, 2)
        XCTAssertEqual(f.originY, 1)
        XCTAssertEqual(f.pixels, [8, 9, 10, 11, 14, 15, 16, 17])
    }
}
