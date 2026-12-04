import Foundation

/// The four alignment anchors of one video frame, in image pixels (origin top-left).
///
/// The subject's right eye is on the image left in an unmirrored frame, as in `lipflow/face.py`
/// (`FaceObs.anchors`: right eye, left eye, nose base, mouth centre).
public struct Anchors: Equatable, Sendable {
    public var rightEye, leftEye, noseBase, mouth: SIMD2<Double>

    public init(rightEye: SIMD2<Double>, leftEye: SIMD2<Double>, noseBase: SIMD2<Double>, mouth: SIMD2<Double>) {
        self.rightEye = rightEye
        self.leftEye = leftEye
        self.noseBase = noseBase
        self.mouth = mouth
    }

    /// `[rightEye, leftEye, noseBase, mouth]`, the row order of the Python 4x2 anchor arrays.
    public init(_ points: [SIMD2<Double>]) {
        precondition(points.count == 4, "anchors are 4 points")
        self.init(rightEye: points[0], leftEye: points[1], noseBase: points[2], mouth: points[3])
    }

    public var points: [SIMD2<Double>] { [rightEye, leftEye, noseBase, mouth] }
}

/// A grayscale frame: the face region only, plus its offset in the full frame (the anchors are in
/// full-frame pixels). Mirrors the `(face crop, (x0, y0))` tuples of `lipflow/camera.py` `face_crop`.
public struct GrayFrame: Sendable {
    public var width: Int, height: Int
    /// Row-major, `width * height` bytes.
    public var pixels: [UInt8]
    public var originX: Int, originY: Int

    public init(width: Int, height: Int, pixels: [UInt8], originX: Int = 0, originY: Int = 0) {
        precondition(pixels.count == width * height, "pixels must hold width * height bytes")
        self.width = width
        self.height = height
        self.pixels = pixels
        self.originX = originX
        self.originY = originY
    }

    /// The region `box` (full-frame pixels, clamped to the image) of a full grayscale image.
    public init(cropping pixels: UnsafeBufferPointer<UInt8>, width: Int, height: Int, bytesPerRow: Int,
                box: FaceBox) {
        let b = box.clamped(width: width, height: height)
        var out = [UInt8](repeating: 0, count: b.width * b.height)
        out.withUnsafeMutableBufferPointer { dst in
            for y in 0..<b.height {
                let src = (b.y0 + y) * bytesPerRow + b.x0
                for x in 0..<b.width { dst[y * b.width + x] = pixels[src + x] }
            }
        }
        self.init(width: b.width, height: b.height, pixels: out, originX: b.x0, originY: b.y0)
    }
}

/// An integer pixel box `[x0, x1) x [y0, y1)` in the full frame.
public struct FaceBox: Equatable, Sendable {
    public var x0, y0, x1, y1: Int
    public init(x0: Int, y0: Int, x1: Int, y1: Int) {
        self.x0 = x0; self.y0 = y0; self.x1 = x1; self.y1 = y1
    }
    public var width: Int { max(0, x1 - x0) }
    public var height: Int { max(0, y1 - y0) }

    public func clamped(width w: Int, height h: Int) -> FaceBox {
        let cx0 = min(max(x0, 0), w), cy0 = min(max(y0, 0), h)
        return FaceBox(x0: cx0, y0: cy0, x1: min(max(x1, cx0), w), y1: min(max(y1, cy0), h))
    }

    /// The face region the capture keeps: the landmarks' bounding square, 1.5x larger, clipped to
    /// the image. Mirrors `lipflow/camera.py` `face_crop` (Python `int()` truncates toward zero).
    public static func around(points: [SIMD2<Double>], imageWidth w: Int, imageHeight h: Int) -> FaceBox? {
        guard let first = points.first else { return nil }
        var lo = first, hi = first
        for p in points { lo = pointwiseMin(lo, p); hi = pointwiseMax(hi, p) }
        let c = (lo + hi) / 2, side = max(hi.x - lo.x, hi.y - lo.y) * 1.5
        return FaceBox(x0: Int(max(c.x - side / 2, 0)), y0: Int(max(c.y - side / 2, 0)),
                       x1: Int(min(c.x + side / 2, Double(w))), y1: Int(min(c.y + side / 2, Double(h))))
    }
}

public enum Gray {
    /// OpenCV `cvtColor(BGR2GRAY)` for 8-bit pixels (`RGB2Gray<uchar>`, 15-bit coefficients),
    /// bit-exact with OpenCV 4.11: the Python app converts its BGR frames this way.
    @inline(__always)
    public static func fromBGR(b: UInt8, g: UInt8, r: UInt8) -> UInt8 {
        UInt8((Int(b) * 3735 + Int(g) * 19235 + Int(r) * 9798 + (1 << 14)) >> 15)
    }
}
