import Foundation

/// `cv2.warpAffine(src, M, dsize, flags=INTER_LINEAR, borderMode=BORDER_CONSTANT, borderValue=0)`
/// for 8-bit single-channel images, bit-exact with OpenCV 4.11 (`imgwarp.cpp` `WarpAffineInvoker`
/// + `remapBilinear`):
///
/// - `M` (source -> destination) is inverted in double precision.
/// - Each destination pixel's source position is computed in fixed point with 1/32-pixel
///   resolution: `X = (round((M1 y + M2) * 1024) + 16 + round(M0 x * 1024)) >> 5`.
/// - It is interpolated with integer bilinear weights that sum to 2^15, then rounded.
/// - Neighbours outside the source read as 0 (black border).
///
/// Only the window `[x0, x0 + width) x [y0, y0 + height)` of the destination is computed: every
/// destination pixel is independent, so this equals cropping the full warp.
public enum Warp {
    static let interBits = 5, interTabSize = 1 << 5
    static let abBits = 10, abScale = 1 << 10
    static let roundDelta = (1 << 10) / (1 << 5) / 2  // AB_SCALE / INTER_TAB_SIZE / 2 = 16

    /// OpenCV `saturate_cast<int>(double)`: round half to even, saturating.
    @inline(__always)
    static func cvRound(_ v: Double) -> Int {
        let r = v.rounded(.toNearestOrEven)
        if r >= Double(Int32.max) { return Int(Int32.max) }
        if r <= Double(Int32.min) { return Int(Int32.min) }
        return Int(r)
    }

    /// The inverse map, as `warpAffine` computes it when `WARP_INVERSE_MAP` is not set.
    static func inverse(_ a: Affine2D) -> [Double] {
        var M = a.m
        var D = M[0] * M[4] - M[1] * M[3]
        D = D != 0 ? 1.0 / D : 0
        let A11 = M[4] * D, A22 = M[0] * D
        M[0] = A11; M[1] *= -D
        M[3] *= -D; M[4] = A22
        let b1 = -M[0] * M[2] - M[1] * M[5]
        let b2 = -M[3] * M[2] - M[4] * M[5]
        M[2] = b1; M[5] = b2
        return M
    }

    public static func affineLinear(_ src: GrayFrame, _ transform: Affine2D,
                                    x0: Int, y0: Int, width: Int, height: Int) -> [UInt8] {
        let M = inverse(transform)
        let sw = src.width, sh = src.height
        let shiftAB = abBits - interBits, mask = interTabSize - 1
        var adelta = [Int](repeating: 0, count: width), bdelta = [Int](repeating: 0, count: width)
        for i in 0..<width {
            let x = Double(x0 + i)
            adelta[i] = cvRound(M[0] * x * Double(abScale))
            bdelta[i] = cvRound(M[3] * x * Double(abScale))
        }
        var out = [UInt8](repeating: 0, count: width * height)
        src.pixels.withUnsafeBufferPointer { S in
            out.withUnsafeMutableBufferPointer { D in
                for j in 0..<height {
                    let y = Double(y0 + j)
                    let X0 = cvRound((M[1] * y + M[2]) * Double(abScale)) + roundDelta
                    let Y0 = cvRound((M[4] * y + M[5]) * Double(abScale)) + roundDelta
                    for i in 0..<width {
                        let X = (X0 + adelta[i]) >> shiftAB, Y = (Y0 + bdelta[i]) >> shiftAB
                        // remap's int16 source coordinates (saturate_cast<short>)
                        let sx = min(max(X >> interBits, Int(Int16.min)), Int(Int16.max))
                        let sy = min(max(Y >> interBits, Int(Int16.min)), Int(Int16.max))
                        let fx = X & mask, fy = Y & mask
                        if sx >= sw || sx + 1 < 0 || sy >= sh || sy + 1 < 0 { continue }  // border: 0
                        // INTER_LINEAR's 2x2 table: (32 - f) and f, scaled to sum to 2^15
                        let w0 = (32 - fy) * (32 - fx) * 32, w1 = (32 - fy) * fx * 32
                        let w2 = fy * (32 - fx) * 32, w3 = fy * fx * 32
                        @inline(__always) func at(_ xx: Int, _ yy: Int) -> Int {
                            (xx >= 0 && xx < sw && yy >= 0 && yy < sh) ? Int(S[yy * sw + xx]) : 0
                        }
                        let sum = at(sx, sy) * w0 + at(sx + 1, sy) * w1 + at(sx, sy + 1) * w2 + at(sx + 1, sy + 1) * w3
                        D[j * width + i] = UInt8(min(max((sum + (1 << 14)) >> 15, 0), 255))
                    }
                }
            }
        }
        return out
    }
}
