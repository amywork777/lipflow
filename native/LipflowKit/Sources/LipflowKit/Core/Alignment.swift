import Foundation

/// A 2x3 affine matrix `[a b c; d e f]` mapping `(x, y)` to `(a x + b y + c, d x + e y + f)`,
/// laid out as OpenCV's `Mat(2, 3, CV_64F)`.
public struct Affine2D: Equatable, Sendable {
    public var m: [Double]  // 6 values, row-major

    public init(_ m: [Double]) {
        precondition(m.count == 6)
        self.m = m
    }

    /// A similarity `x' = a x - b y + tx`, `y' = b x + a y + ty`.
    public init(a: Double, b: Double, tx: Double, ty: Double) {
        self.m = [a, -b, tx, b, a, ty]
    }

    public func apply(_ p: SIMD2<Double>) -> SIMD2<Double> {
        SIMD2(p.x * m[0] + p.y * m[1] + m[2], p.x * m[3] + p.y * m[4] + m[5])
    }

    public var isFinite: Bool { m.allSatisfy { $0.isFinite } }
}

/// OpenCV's `cv::RNG` (multiply-with-carry), used to replay the subsets LMEDS draws.
struct OpenCVRNG {
    var state: UInt64

    init(_ seed: UInt64) { state = seed == 0 ? 0xffff_ffff : seed }

    mutating func next() -> UInt32 {
        state = UInt64(UInt32(truncatingIfNeeded: state)) &* 4_164_903_690 &+ (state >> 32)
        return UInt32(truncatingIfNeeded: state)
    }

    /// `cv::RNG::uniform(int a, int b)`: `a == b ? a : next() % (b - a) + a`.
    mutating func uniform(_ a: Int, _ b: Int) -> Int {
        a == b ? a : Int(next() % UInt32(b - a)) + a
    }
}

/// `cv2.estimateAffinePartial2D(from, to, method=cv2.LMEDS)` with OpenCV's defaults
/// (confidence 0.99, maxIters 2000, refineIters 10), replayed exactly
/// (`modules/calib3d/src/ptsetreg.cpp`, OpenCV 4.x):
///
/// 1. `LMeDSPointSetRegistrator::run`: `niters = RANSACUpdateNumIters(0.99, 0.45, 2, 2000)` = 13
///    random 2-point subsets drawn by `cv::RNG(-1)` (`getSubset`; with 2 points `checkSubset`
///    never rejects, so the draws do not depend on the data). Each gives the exact similarity
///    through both points (`AffinePartial2DEstimatorCallback::runKernel`); its error is the median
///    (`nth_element` at `count / 2`) of the float squared reprojection errors, and the first model
///    with the strictly lowest median wins. For 4 points the 13 draws cover 5 of the 6 pairs:
///    points 1 and 3 (left eye, mouth) are never paired. Trying all 6 pairs instead would differ
///    from OpenCV in ~1% of fits with an outlier.
/// 2. Inliers: squared error `<= (2.5 * 1.4826 * (1 + 5 / (n - 2)) * sqrt(median))^2` (sigma at
///    least 0.001), `findInliers`.
/// 3. With more than 2 points, refine on the inliers with `LMSolver` (10 iterations). The problem
///    is linear in `(a, b, tx, ty)`, so OpenCV's Levenberg-Marquardt lands on the least-squares
///    solution (to ~1e-11 on our tests); it is computed here in closed form.
///
/// Returns nil where OpenCV returns an empty matrix (no finite model, or fewer than 2 inliers).
public enum SimilarityFit {
    /// OpenCV `RANSACUpdateNumIters(p, ep, modelPoints, maxIters)`.
    static func ransacUpdateNumIters(p: Double, ep: Double, modelPoints: Int, maxIters: Int) -> Int {
        let num = log(max(1 - p, Double.leastNormalMagnitude))
        let denomBase = 1 - pow(1 - ep, Double(modelPoints))
        if denomBase < Double.leastNormalMagnitude { return 0 }
        let denom = log(denomBase)
        if denom >= 0 || -num >= Double(maxIters) * -denom { return maxIters }
        return Int((num / denom).rounded(.toNearestOrEven))  // cvRound
    }

    /// The ordered index pairs LMEDS tries for `count` points (OpenCV `getSubset` with `RNG(-1)`).
    static func lmedsSubsets(count: Int) -> [(Int, Int)] {
        let niters = max(ransacUpdateNumIters(p: 0.99, ep: 0.45, modelPoints: 2, maxIters: 2000), 3)
        var rng = OpenCVRNG(UInt64.max)
        var out: [(Int, Int)] = []
        for _ in 0..<niters {
            let i0 = rng.uniform(0, count)
            var i1 = rng.uniform(0, count)
            while i1 == i0 { i1 = rng.uniform(0, count) }
            out.append((i0, i1))
        }
        return out
    }

    private static let subsets4 = lmedsSubsets(count: 4)

    /// `AffinePartial2DEstimatorCallback::runKernel`: the similarity through two point pairs.
    static func twoPointModel(_ f0: SIMD2<Float>, _ f1: SIMD2<Float>, _ t0: SIMD2<Float>, _ t1: SIMD2<Float>) -> Affine2D {
        let x1 = Double(f0.x), y1 = Double(f0.y), x2 = Double(f1.x), y2 = Double(f1.y)
        let X1 = Double(t0.x), Y1 = Double(t0.y), X2 = Double(t1.x), Y2 = Double(t1.y)
        let d = 1.0 / ((x1 - x2) * (x1 - x2) + (y1 - y2) * (y1 - y2))
        let S0 = d * ((X1 - X2) * (x1 - x2) + (Y1 - Y2) * (y1 - y2))
        let S1 = d * ((Y1 - Y2) * (x1 - x2) - (X1 - X2) * (y1 - y2))
        let S2 = d * ((Y1 - Y2) * (x1 * y2 - x2 * y1) - (X1 * y2 - X2 * y1) * (y1 - y2) - (X1 * x2 - X2 * x1) * (x1 - x2))
        let S3 = d * (-(X1 - X2) * (x1 * y2 - x2 * y1) - (Y1 * x2 - Y2 * x1) * (x1 - x2) - (Y1 * y2 - Y2 * y1) * (y1 - y2))
        return Affine2D([S0, -S1, S2, S1, S0, S3])
    }

    /// `Affine2DEstimatorCallback::computeError`: float squared reprojection errors.
    static func squaredErrors(_ model: Affine2D, from: [SIMD2<Float>], to: [SIMD2<Float>]) -> [Float] {
        let F0 = Float(model.m[0]), F1 = Float(model.m[1]), F2 = Float(model.m[2])
        let F3 = Float(model.m[3]), F4 = Float(model.m[4]), F5 = Float(model.m[5])
        var err = [Float](repeating: 0, count: from.count)
        for i in 0..<from.count {
            let f = from[i], t = to[i]
            let a: Float = F0 * f.x + F1 * f.y + F2 - t.x
            let b: Float = F3 * f.x + F4 * f.y + F5 - t.y
            err[i] = a * a + b * b
        }
        return err
    }

    /// The value `std::nth_element` puts at `count / 2`, comparing the floats' bit patterns as
    /// OpenCV does (`errf.ptr<int>()`): non-negative floats order the same, NaN sorts last.
    static func median(_ err: [Float]) -> Float {
        let bits = err.map { Int32(bitPattern: $0.bitPattern) }.sorted()
        return Float(bitPattern: UInt32(bitPattern: bits[err.count / 2]))
    }

    /// `estimateAffinePartial2D(from, to, method=LMEDS)`; see the type's documentation.
    public static func lmeds(from: [SIMD2<Float>], to: [SIMD2<Float>]) -> Affine2D? {
        let count = from.count
        precondition(count == to.count)
        guard count >= 2 else { return nil }
        if count == 2 {  // count == modelPoints: the exact model, no refinement
            let model = twoPointModel(from[0], from[1], to[0], to[1])
            return model
        }
        let subsets = count == 4 ? subsets4 : lmedsSubsets(count: count)
        var minMedian = Double.greatestFiniteMagnitude
        var best: Affine2D?
        for (i0, i1) in subsets {
            let model = twoPointModel(from[i0], from[i1], to[i0], to[i1])
            let med = Double(median(squaredErrors(model, from: from, to: to)))
            if med < minMedian {
                minMedian = med
                best = model
            }
        }
        guard let model = best else { return nil }
        var sigma = 2.5 * 1.4826 * (1 + 5.0 / Double(count - 2)) * minMedian.squareRoot()
        sigma = max(sigma, 0.001)
        let threshold = Float(sigma * sigma)
        let err = squaredErrors(model, from: from, to: to)
        var inFrom: [SIMD2<Float>] = [], inTo: [SIMD2<Float>] = []
        for i in 0..<count where err[i] <= threshold {
            inFrom.append(from[i])
            inTo.append(to[i])
        }
        guard inFrom.count >= 2 else { return nil }
        // Refinement (LMSolver on the inliers): the least-squares similarity. Keep the LMEDS model
        // if the inliers are degenerate, as a failed solve would leave it unchanged.
        return leastSquares(from: inFrom, to: inTo) ?? model
    }

    /// The least-squares similarity mapping `from` onto `to` (closed form), nil if `from` has no
    /// spread or the result is not finite.
    public static func leastSquares(from: [SIMD2<Float>], to: [SIMD2<Float>]) -> Affine2D? {
        let n = Double(from.count)
        guard from.count >= 1, from.count == to.count else { return nil }
        var mf = SIMD2<Double>(0, 0), mt = SIMD2<Double>(0, 0)
        for i in 0..<from.count {
            mf += SIMD2(Double(from[i].x), Double(from[i].y))
            mt += SIMD2(Double(to[i].x), Double(to[i].y))
        }
        mf /= n
        mt /= n
        var den = 0.0, sa = 0.0, sb = 0.0
        for i in 0..<from.count {
            let p = SIMD2(Double(from[i].x), Double(from[i].y)) - mf
            let q = SIMD2(Double(to[i].x), Double(to[i].y)) - mt
            den += p.x * p.x + p.y * p.y
            sa += p.x * q.x + p.y * q.y
            sb += p.x * q.y - p.y * q.x
        }
        guard den > 0 else { return nil }
        let a = sa / den, b = sb / den
        let fit = Affine2D(a: a, b: b, tx: mt.x - (a * mf.x - b * mf.y), ty: mt.y - (b * mf.x + a * mf.y))
        return fit.isFinite ? fit : nil
    }
}
