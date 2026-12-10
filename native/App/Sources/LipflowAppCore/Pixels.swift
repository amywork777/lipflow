import Foundation

// The camera keeps grayscale face crops with LipflowKit (`FaceTracker.detect(_:).faceBox`,
// `GrayFrame(pixelBuffer:box:)`, bit-exact with OpenCV's BGR2GRAY). This is only the HUD's view.

/// The HUD's mouth close-up: mirrored like a mirror, BGRA pixels plus the lip contour on them.
/// Port of `camera.mouth_view` (without the drawing, which SwiftUI does).
public struct MouthThumbnail: Sendable {
    public static let width = 240
    public static let height = 150

    /// width × height × 4 bytes, BGRA, opaque.
    public var bgra: [UInt8]
    /// Lip points in thumbnail pixels (already mirrored); empty without a face.
    public var lips: [SIMD2<Double>]
    public var hasFace: Bool

    /// `lips` in camera-frame pixels (top-left origin, unmirrored), or nil when no face was found:
    /// then the whole frame is shown, dimmed, so you can see how to line yourself up.
    public static func render(bgra base: UnsafeRawPointer, bytesPerRow: Int, width: Int, height: Int,
                              lips: [SIMD2<Double>]?) -> MouthThumbnail {
        let ow = MouthThumbnail.width
        let oh = MouthThumbnail.height
        if let lips, lips.count >= 3 {
            let xs = lips.map { $0.x }
            let ys = lips.map { $0.y }
            let cx = xs.reduce(0, +) / Double(xs.count)
            let cy = ys.reduce(0, +) / Double(ys.count)
            let halfW = max((xs.max() ?? 0) - (xs.min() ?? 0), 10) * 0.9
            let halfH = halfW * Double(oh) / Double(ow)
            let x0 = cx - halfW
            let y0 = cy - halfH
            let scale = Double(ow) / (2 * halfW)
            let pixels = sample(base, bytesPerRow, width, height, dim: 1) { u, v in
                (x0 + Double(ow - 1 - u) / scale, y0 + Double(v) / scale)
            }
            let points = lips.map { p in SIMD2(Double(ow - 1) - (p.x - x0) * scale, (p.y - y0) * scale) }
            return MouthThumbnail(bgra: pixels, lips: points, hasFace: true)
        }
        let scale = max(Double(ow) / Double(width), Double(oh) / Double(height))
        let cx = Double(width - 1) / 2
        let cy = Double(height - 1) / 2
        let pixels = sample(base, bytesPerRow, width, height, dim: 0.45) { u, v in
            (cx + (Double(ow - 1 - u) - Double(ow - 1) / 2) / scale, cy + (Double(v) - Double(oh - 1) / 2) / scale)
        }
        return MouthThumbnail(bgra: pixels, lips: [], hasFace: false)
    }

    /// Bilinear sampling with replicated borders; `map(u, v)` gives the source position.
    private static func sample(_ base: UnsafeRawPointer, _ bytesPerRow: Int, _ width: Int, _ height: Int,
                               dim: Double, _ map: (Int, Int) -> (Double, Double)) -> [UInt8] {
        let ow = MouthThumbnail.width
        let oh = MouthThumbnail.height
        let src = base.assumingMemoryBound(to: UInt8.self)
        let maxX = Double(width - 1)
        let maxY = Double(height - 1)
        return [UInt8](unsafeUninitializedCapacity: ow * oh * 4) { out, count in
            for v in 0..<oh {
                for u in 0..<ow {
                    let (sx, sy) = map(u, v)
                    let fx = min(max(sx, 0), maxX)
                    let fy = min(max(sy, 0), maxY)
                    let ix = Int(fx)
                    let iy = Int(fy)
                    let ix1 = min(ix + 1, width - 1)
                    let iy1 = min(iy + 1, height - 1)
                    let ax = fx - Double(ix)
                    let ay = fy - Double(iy)
                    let p00 = src + iy * bytesPerRow + ix * 4
                    let p01 = src + iy * bytesPerRow + ix1 * 4
                    let p10 = src + iy1 * bytesPerRow + ix * 4
                    let p11 = src + iy1 * bytesPerRow + ix1 * 4
                    let o = (v * ow + u) * 4
                    for c in 0..<3 {
                        let top = Double(p00[c]) * (1 - ax) + Double(p01[c]) * ax
                        let bottom = Double(p10[c]) * (1 - ax) + Double(p11[c]) * ax
                        let value = (top * (1 - ay) + bottom * ay) * dim
                        out[o + c] = UInt8(min(255, max(0, value.rounded())))
                    }
                    out[o + 3] = 255
                }
            }
            count = ow * oh * 4
        }
    }
}
