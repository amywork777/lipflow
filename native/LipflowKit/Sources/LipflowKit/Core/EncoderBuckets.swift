import Foundation

/// The encoder's fixed input lengths ("buckets") and the bookkeeping around them. Mirrors
/// `native/export/modules.py` (`ENCODER_BUCKETS`, `bucket_for`, `pad_frames`); the contract is in
/// DESIGN.md ("Model contract").
///
/// The Neural Engine runs fixed shapes, so the encoder takes one of a few enumerated lengths: a clip
/// of `count` frames is zero-padded to the smallest bucket >= `count`, its real length is passed as
/// `length`, and the model masks the padding. The first `count` rows of its outputs are the unpadded
/// encoder's; the rest are dropped (`copyPrefix`).
public enum EncoderBuckets {
    /// Enumerated input lengths, in frames at 25 fps: steps of 32 (1.28 s) up to 256 (10 s), then
    /// about +20% per step up to the 60 s limit.
    public static let sizes = [32, 64, 96, 128, 160, 192, 224, 256, 320, 384, 448, 512, 640, 768, 1024, 1500]
    public static let minFrames = 8
    public static let maxFrames = 1500
    /// The buckets of clips up to 10 s: almost every dictation and every live preview of one. Worth
    /// compiling before the first dictation (`LipReader.prewarm`).
    public static let common = sizes.filter { $0 <= 256 }

    /// The smallest bucket that holds `frames` frames, or nil outside `minFrames...maxFrames`.
    public static func bucket(for frames: Int) -> Int? {
        guard (minFrames...maxFrames).contains(frames) else { return nil }
        return sizes.first { $0 >= frames }
    }

    /// Copies the first `keep` entries along `axis` of a float array (`shape`, element `strides`,
    /// as Core ML reports them; outputs may be padded) into `dst`, contiguous row-major, with
    /// `shape[axis]` replaced by `keep`. Runs that are contiguous in the source are copied whole.
    public static func copyPrefix(_ src: UnsafePointer<Float>, shape: [Int], strides: [Int], axis: Int, keep: Int,
                                  into dst: UnsafeMutablePointer<Float>) {
        precondition(shape.count == strides.count && shape.indices.contains(axis), "bad shape or axis")
        precondition((0...shape[axis]).contains(keep), "keep exceeds the axis")
        var outer = shape
        outer[axis] = keep
        // Inner block: the dimensions after `axis`, whole.
        let innerShape = Array(shape[(axis + 1)...]), innerStrides = Array(strides[(axis + 1)...])
        let inner = innerShape.reduce(1, *)
        let innerContiguous = innerStrides == contiguousStrides(innerShape)
        let outerCount = outer[0...axis].reduce(1, *)
        guard outerCount > 0, inner > 0 else { return }
        var index = [Int](repeating: 0, count: axis + 1)
        var offset = 0  // source offset of `index`
        var w = 0
        for _ in 0..<outerCount {
            if innerContiguous {
                (dst + w).update(from: src + offset, count: inner)
            } else {
                var k = 0
                forEachOffset(shape: innerShape, strides: innerStrides) { o in
                    dst[w + k] = src[offset + o]
                    k += 1
                }
            }
            w += inner
            var d = axis  // next outer index, row-major
            while d >= 0 {
                index[d] += 1
                offset += strides[d]
                if index[d] < outer[d] { break }
                offset -= strides[d] * outer[d]
                index[d] = 0
                d -= 1
            }
        }
    }

    /// Row-major element strides of `shape`.
    public static func contiguousStrides(_ shape: [Int]) -> [Int] {
        var strides = [Int](repeating: 1, count: shape.count)
        var s = 1
        for d in stride(from: shape.count - 1, through: 0, by: -1) {
            strides[d] = s
            s *= shape[d]
        }
        return strides
    }

    /// Calls `body(storageOffset)` for every element of `shape` in row-major order.
    static func forEachOffset(shape: [Int], strides: [Int], _ body: (Int) -> Void) {
        guard !shape.isEmpty else { body(0); return }
        let total = shape.reduce(1, *)
        guard total > 0 else { return }
        var index = [Int](repeating: 0, count: shape.count)
        var offset = 0
        for _ in 0..<total {
            body(offset)
            var d = shape.count - 1
            while d >= 0 {
                index[d] += 1
                offset += strides[d]
                if index[d] < shape[d] { break }
                offset -= strides[d] * shape[d]
                index[d] = 0
                d -= 1
            }
        }
    }
}
