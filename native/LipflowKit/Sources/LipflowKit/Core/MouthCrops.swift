import Foundation

/// Aligned 96x96 mouth crops, the model's input. Mirrors `lipflow/face.py` `mouth_rois`
/// (Auto-AVSR's VideoProcess): interpolate missing anchors, smooth them over time, fit a
/// similarity onto the mean face, warp to 256x256 and cut the patch centred on the mouth.
public enum MouthCrops {
    public static let crop = 96
    public static let warpSize = 256
    /// Landmarks are smoothed over +-windowMargin / 2 frames (`face.WINDOW_MARGIN`).
    public static let windowMargin = 12

    /// `face.STABLE_REFERENCE` as float32 (`_REFERENCE32`): the mean face's right-eye, left-eye,
    /// nose-base (dlib 31-35) and mouth (dlib 48-67) centres, from `lipflow/mean_face.npy`.
    public static let stableReference: [SIMD2<Float>] = [
        SIMD2(102.07394409179688, 94.27230072021484),
        SIMD2(156.36131286621094, 93.57815551757812),
        SIMD2(129.0037384033203, 135.90342712402344),
        SIMD2(129.31336975097656, 157.822998046875),
    ]

    /// Resample a capture to 25 fps (`Resample.indices`), then `mouth_rois`.
    /// Returns `T * 96 * 96` bytes (T = the resampled frame count), or nil if no frame has a face.
    public static func make(times: [Double], frames: [GrayFrame], anchors: [Anchors?]) -> [UInt8]? {
        let n = min(times.count, frames.count, anchors.count)
        guard n > 0 else { return nil }
        let idx = Resample.indices(times: Array(times.prefix(n)), count: n)
        return rois(frames: idx.map { frames[$0] }, anchors: idx.map { anchors[$0] })
    }

    /// `face.mouth_rois(frames, anchors)` without resampling: one 96x96 patch per frame, or nil if
    /// no frame has anchors. `start`/`stop` return only those frames' patches (exactly as the full
    /// call would).
    public static func rois(frames: [GrayFrame], anchors: [Anchors?], start: Int = 0, stop: Int? = nil) -> [UInt8]? {
        let raw = anchors.map { $0.map { a in a.points.map { SIMD2<Float>(Float($0.x), Float($0.y)) } } }
        guard let lms = interpolate(raw) else { return nil }
        let stop = stop ?? frames.count
        var out: [UInt8] = []
        out.reserveCapacity(max(0, stop - start) * crop * crop)
        for i in start..<max(start, stop) {
            out.append(contentsOf: patch(frames[i], lms: lms, i: i))
        }
        return out
    }

    /// `face._interpolate`: linear interpolation of missing anchors between detections, constant
    /// before the first and after the last. float32 arithmetic, as numpy does on the float32 arrays.
    public static func interpolate(_ anchors: [[SIMD2<Float>]?]) -> [[SIMD2<Float>]]? {
        let valid = anchors.indices.filter { anchors[$0] != nil }
        guard let first = valid.first, let last = valid.last else { return nil }
        var out = anchors
        for (a, b) in zip(valid, valid.dropFirst()) where b - a > 1 {
            let pa = out[a]!, pb = out[b]!
            for k in 1..<(b - a) {
                let w = Float(Double(k) / Double(b - a))  // a Python float times a float32 array
                out[a + k] = (0..<pa.count).map { pa[$0] + (pb[$0] - pa[$0]) * w }
            }
        }
        for i in 0..<first { out[i] = out[first] }
        for i in (last + 1)..<out.count { out[i] = out[last] }
        return out.map { $0! }
    }

    /// The temporally smoothed anchors of frame i: the mean over +-m frames
    /// (`m = min(6, i, n - 1 - i)`), re-centred on frame i's own centroid. float32, accumulated in
    /// order like numpy's axis-0 mean.
    public static func smoothed(_ lms: [[SIMD2<Float>]], i: Int) -> [SIMD2<Float>] {
        let n = lms.count
        let m = min(windowMargin / 2, i, n - 1 - i)
        let k = lms[i].count
        var s = lms[i - m]
        for j in (i - m + 1)..<(i + m + 1) {
            for p in 0..<k { s[p] += lms[j][p] }
        }
        let count = Float(2 * m + 1)
        for p in 0..<k { s[p] /= count }
        let shift = centroid(lms[i]) - centroid(s)
        for p in 0..<k { s[p] += shift }
        return s
    }

    static func centroid(_ pts: [SIMD2<Float>]) -> SIMD2<Float> {
        var c = pts[0]
        for p in pts.dropFirst() { c += p }
        return c / Float(pts.count)
    }

    /// The similarity taking frame i's (smoothed) anchors, in full-frame pixels, onto the reference.
    /// `cv2.estimateAffinePartial2D(smoothed, REF, method=LMEDS)`, falling back to the frame's raw
    /// anchors (Python: RANSAC, here least squares: only reached for degenerate anchors), and
    /// finally to a translation of the mouth onto the reference mouth.
    public static func transform(_ lms: [[SIMD2<Float>]], i: Int) -> (Affine2D, mouth: SIMD2<Double>) {
        let s = smoothed(lms, i: i)
        let tf = SimilarityFit.lmeds(from: s, to: stableReference)
            ?? SimilarityFit.leastSquares(from: lms[i], to: stableReference)
            ?? Affine2D(a: 1, b: 0, tx: Double(stableReference[3].x - s[3].x), ty: Double(stableReference[3].y - s[3].y))
        let mouth = tf.apply(SIMD2(Double(s[3].x), Double(s[3].y)))
        return (tf, mouth)
    }

    /// `face._mouth_patch`: the aligned 96x96 mouth patch of frame i.
    public static func patch(_ frame: GrayFrame, lms: [[SIMD2<Float>]], i: Int) -> [UInt8] {
        let half = crop / 2
        var (tf, mouth) = transform(lms, i: i)
        // The image is the face region: shift the translation to its pixels.
        let ox = Double(frame.originX), oy = Double(frame.originY)
        if ox != 0 || oy != 0 {
            tf.m[2] += tf.m[0] * ox + tf.m[1] * oy
            tf.m[5] += tf.m[3] * ox + tf.m[4] * oy
        }
        // int(round(clip(v, 48, 208))): numpy rounds half to even
        func centre(_ v: Double) -> Int {
            let c = min(max(v, Double(half)), Double(warpSize - half))
            return Int(c.rounded(.toNearestOrEven))
        }
        let cx = centre(mouth.x), cy = centre(mouth.y)
        return Warp.affineLinear(frame, tf, x0: cx - half, y0: cy - half, width: crop, height: crop)
    }
}
