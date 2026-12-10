#if canImport(Vision) && canImport(CoreVideo)
import CoreGraphics
import CoreVideo
import Foundation
import ImageIO
import Vision

/// Apple Vision face landmarks for one video frame, mapped onto the anchors the model's alignment
/// expects (replacing `lipflow/face.py` `FaceTracker` + `FaceObs`, which use MediaPipe).
///
/// Mapping (to be checked against MediaPipe on the benchmark, see DESIGN.md "Acceptance"):
/// - Eyes: the centre (mean) of the `leftEye` / `rightEye` regions. They are assigned by image
///   position, not by Vision's names: the eye on the image left is the anchor "right eye" (the
///   subject's right eye in an unmirrored frame, dlib 36-41), whatever Vision calls it.
/// - Nose base (dlib 31-35, the nostril line): the mean of the three lowest points (largest image y)
///   of the `nose` region.
/// - Mouth: the mean of the `outerLips` centre and the `innerLips` centre (MediaPipe's anchor
///   averages 20 outer and 20 inner lip points, i.e. both outlines weigh the same).
/// - `mouthOpen`: the inner lips' vertical extent over the outer lips' horizontal extent
///   (MediaPipe: inner-lip midpoint gap over corner-to-corner width).
/// Points are in image pixels with the origin top-left (Vision's are normalised, origin bottom-left).
public final class FaceTracker {
    private let handler = VNSequenceRequestHandler()
    private let request = VNDetectFaceLandmarksRequest()

    public init() {}

    /// Everything one frame's landmarks give.
    public struct Observation {
        public var anchors: Anchors
        public var mouthOpen: Double
        /// The outer lip outline (for the HUD).
        public var lips: [SIMD2<Double>]
        /// Every landmark point.
        public var points: [SIMD2<Double>]
        /// The face region to keep in a `GrayFrame` (`FaceBox.around(points:)`, as `face_crop`).
        public var faceBox: FaceBox
    }

    public func observe(_ pixelBuffer: CVPixelBuffer) -> (anchors: Anchors, mouthOpen: Double, lips: [SIMD2<Double>])? {
        guard let o = detect(pixelBuffer) else { return nil }
        return (o.anchors, o.mouthOpen, o.lips)
    }

    /// The largest face's landmarks, or nil without a face. The frame should be upright (`.up`,
    /// as camera frames on the Mac are): the points are then in the buffer's own pixels. With
    /// another orientation Vision reports them in the upright image, whose size differs.
    public func detect(_ pixelBuffer: CVPixelBuffer, orientation: CGImagePropertyOrientation = .up) -> Observation? {
        do {
            try handler.perform([request], on: pixelBuffer, orientation: orientation)
        } catch {
            return nil
        }
        guard let faces = request.results, !faces.isEmpty else { return nil }
        let face = faces.max { a, b in
            a.boundingBox.width * a.boundingBox.height < b.boundingBox.width * b.boundingBox.height
        }!
        guard let lm = face.landmarks else { return nil }
        let w = CVPixelBufferGetWidth(pixelBuffer), h = CVPixelBufferGetHeight(pixelBuffer)
        let size = CGSize(width: w, height: h)

        func pixels(_ region: VNFaceLandmarkRegion2D?) -> [SIMD2<Double>] {
            guard let region, region.pointCount > 0 else { return [] }
            return region.pointsInImage(imageSize: size).map { SIMD2(Double($0.x), Double(h) - Double($0.y)) }
        }
        let eyeA = pixels(lm.leftEye), eyeB = pixels(lm.rightEye)
        let nose = pixels(lm.nose), outer = pixels(lm.outerLips), inner = pixels(lm.innerLips)
        guard !eyeA.isEmpty, !eyeB.isEmpty, nose.count >= 3, !outer.isEmpty, !inner.isEmpty else { return nil }

        let ca = FaceTracker.mean(eyeA), cb = FaceTracker.mean(eyeB)
        let (rightEye, leftEye) = ca.x <= cb.x ? (ca, cb) : (cb, ca)
        let noseBase = FaceTracker.mean(Array(nose.sorted { $0.y > $1.y }.prefix(3)))
        let mouth = (FaceTracker.mean(outer) + FaceTracker.mean(inner)) / 2
        let anchors = Anchors(rightEye: rightEye, leftEye: leftEye, noseBase: noseBase, mouth: mouth)

        let width = (outer.map { $0.x }.max()! - outer.map { $0.x }.min()!) + 1e-6
        let gap = inner.map { $0.y }.max()! - inner.map { $0.y }.min()!
        let all = pixels(lm.allPoints)
        let points = all.isEmpty ? eyeA + eyeB + nose + outer + inner : all
        let box = FaceBox.around(points: points, imageWidth: w, imageHeight: h)
            ?? FaceBox(x0: 0, y0: 0, x1: w, y1: h)
        return Observation(anchors: anchors, mouthOpen: gap / width, lips: outer, points: points, faceBox: box)
    }

    static func mean(_ pts: [SIMD2<Double>]) -> SIMD2<Double> {
        pts.reduce(SIMD2<Double>(0, 0), +) / Double(pts.count)
    }
}

public extension GrayFrame {
    /// The `box` region (the whole frame if nil) of a camera frame, as the grey the model expects.
    /// - 32BGRA: OpenCV's `BGR2GRAY` (`Gray.fromBGR`), as the Python app.
    /// - 420YpCbCr8BiPlanar full range: the luma plane as is (BT.601 luma is the same weighting).
    /// - 420YpCbCr8BiPlanar video range: luma expanded from 16...235 to 0...255.
    /// Returns nil for other pixel formats.
    init?(pixelBuffer: CVPixelBuffer, box: FaceBox? = nil) {
        let w = CVPixelBufferGetWidth(pixelBuffer), h = CVPixelBufferGetHeight(pixelBuffer)
        let b = (box ?? FaceBox(x0: 0, y0: 0, x1: w, y1: h)).clamped(width: w, height: h)
        guard b.width > 0, b.height > 0 else { return nil }
        let format = CVPixelBufferGetPixelFormatType(pixelBuffer)
        CVPixelBufferLockBaseAddress(pixelBuffer, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(pixelBuffer, .readOnly) }
        var out = [UInt8](repeating: 0, count: b.width * b.height)
        switch format {
        case kCVPixelFormatType_32BGRA:
            guard let base = CVPixelBufferGetBaseAddress(pixelBuffer) else { return nil }
            let rowBytes = CVPixelBufferGetBytesPerRow(pixelBuffer)
            let p = base.assumingMemoryBound(to: UInt8.self)
            for y in 0..<b.height {
                let row = p + (b.y0 + y) * rowBytes + b.x0 * 4
                for x in 0..<b.width {
                    out[y * b.width + x] = Gray.fromBGR(b: row[4 * x], g: row[4 * x + 1], r: row[4 * x + 2])
                }
            }
        case kCVPixelFormatType_420YpCbCr8BiPlanarFullRange, kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange:
            guard let base = CVPixelBufferGetBaseAddressOfPlane(pixelBuffer, 0) else { return nil }
            let rowBytes = CVPixelBufferGetBytesPerRowOfPlane(pixelBuffer, 0)
            let p = base.assumingMemoryBound(to: UInt8.self)
            let video = format == kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange
            for y in 0..<b.height {
                let row = p + (b.y0 + y) * rowBytes + b.x0
                for x in 0..<b.width {
                    let v = Int(row[x])
                    out[y * b.width + x] = video ? UInt8(min(max(((v - 16) * 255 + 109) / 219, 0), 255)) : UInt8(v)
                }
            }
        default:
            return nil
        }
        self.init(width: b.width, height: b.height, pixels: out, originX: b.x0, originY: b.y0)
    }
}
#endif
