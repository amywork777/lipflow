import XCTest
@testable import LipflowKit

final class EncoderBucketsTests: XCTestCase {
    func testBucketsMatchTheExport() {
        // native/export/modules.py ENCODER_BUCKETS (the enumerated shapes of LipflowEncoder)
        XCTAssertEqual(EncoderBuckets.sizes, [32, 64, 96, 128, 160, 192, 224, 256, 320, 384, 448, 512, 640, 768, 1024, 1500])
        XCTAssertEqual(EncoderBuckets.sizes, EncoderBuckets.sizes.sorted())
        XCTAssertEqual(EncoderBuckets.sizes.last, EncoderBuckets.maxFrames)
        XCTAssertEqual(EncoderBuckets.common, [32, 64, 96, 128, 160, 192, 224, 256])
    }

    func testSmallestBucketThatFits() {
        XCTAssertNil(EncoderBuckets.bucket(for: 7))
        XCTAssertEqual(EncoderBuckets.bucket(for: 8), 32)
        XCTAssertEqual(EncoderBuckets.bucket(for: 32), 32)
        XCTAssertEqual(EncoderBuckets.bucket(for: 33), 64)
        XCTAssertEqual(EncoderBuckets.bucket(for: 150), 160)
        XCTAssertEqual(EncoderBuckets.bucket(for: 256), 256)
        XCTAssertEqual(EncoderBuckets.bucket(for: 257), 320)
        XCTAssertEqual(EncoderBuckets.bucket(for: 1025), 1500)
        XCTAssertEqual(EncoderBuckets.bucket(for: 1500), 1500)
        XCTAssertNil(EncoderBuckets.bucket(for: 1501))
        for t in EncoderBuckets.minFrames...EncoderBuckets.maxFrames {
            let b = EncoderBuckets.bucket(for: t)!
            XCTAssertGreaterThanOrEqual(b, t)
            if let i = EncoderBuckets.sizes.firstIndex(of: b), i > 0 {
                XCTAssertLessThan(EncoderBuckets.sizes[i - 1], t, "bucket \(b) for \(t) is not the smallest")
            }
        }
    }

    func testPaddedInputLayout() {
        let side = MouthCrops.crop, n = Normalize.size, o = (side - n) / 2
        let count = 3, frames = 32
        var crops = [UInt8](repeating: 0, count: count * side * side)
        for t in 0..<count {
            for y in 0..<side {
                for x in 0..<side { crops[(t * side + y) * side + x] = UInt8((t * 50 + y + 2 * x) % 256) }
            }
        }
        var out = [Float](repeating: .nan, count: frames * n * n)
        var written = Set<Int>()
        Normalize.fill(crops, count: count, paddedTo: frames) { i, v in
            out[i] = v
            written.insert(i)
        }
        XCTAssertEqual(written.count, out.count)  // every element, padding included
        let plain = Normalize.frames(crops, count: count)
        XCTAssertEqual(Array(out[0..<(count * n * n)]), plain)
        XCTAssertTrue(out[(count * n * n)...].allSatisfy { $0 == 0 })
        // frame 2, row 5, column 7 of the centre crop
        let v = Float(crops[(2 * side + 5 + o) * side + 7 + o])
        XCTAssertEqual(out[(2 * n + 5) * n + 7], (v / 255 - Normalize.mean) / Normalize.std)
        // no padding when the clip fills the bucket
        var k = 0
        Normalize.fill(crops, count: count, paddedTo: count) { _, _ in k += 1 }
        XCTAssertEqual(k, count * n * n)
    }

    /// The first `keep` frames of ctc_logp (1, Tb, V) and mem_kv (12, 12, Tb, 64), contiguous or padded.
    func testCopyPrefixMatchesIndexing() {
        func check(shape: [Int], strides: [Int], axis: Int, keep: Int, file: StaticString = #filePath, line: UInt = #line) {
            let storage = zip(shape, strides).map { ($0 - 1) * $1 }.reduce(0, +) + 1
            let src = (0..<storage).map { Float($0) }
            var outShape = shape
            outShape[axis] = keep
            var dst = [Float](repeating: -1, count: outShape.reduce(1, *))
            src.withUnsafeBufferPointer { s in
                dst.withUnsafeMutableBufferPointer { d in
                    EncoderBuckets.copyPrefix(s.baseAddress!, shape: shape, strides: strides, axis: axis, keep: keep,
                                              into: d.baseAddress!)
                }
            }
            // reference: walk the output's row-major index, read the source by strides
            var want = [Float]()
            var index = [Int](repeating: 0, count: shape.count)
            for _ in 0..<dst.count {
                want.append(src[zip(index, strides).map(*).reduce(0, +)])
                var d = shape.count - 1
                while d >= 0 {
                    index[d] += 1
                    if index[d] < outShape[d] { break }
                    index[d] = 0
                    d -= 1
                }
            }
            XCTAssertEqual(dst, want, "shape \(shape) strides \(strides) axis \(axis) keep \(keep)", file: file, line: line)
        }
        let ctc = [1, 7, 5], mem = [3, 2, 7, 4]
        check(shape: ctc, strides: EncoderBuckets.contiguousStrides(ctc), axis: 1, keep: 4)
        check(shape: ctc, strides: [7 * 8, 8, 1], axis: 1, keep: 4)           // rows padded to 8
        check(shape: ctc, strides: EncoderBuckets.contiguousStrides(ctc), axis: 1, keep: 7)
        check(shape: mem, strides: EncoderBuckets.contiguousStrides(mem), axis: 2, keep: 3)
        check(shape: mem, strides: [2 * 7 * 6, 7 * 6, 6, 1], axis: 2, keep: 3) // last dimension padded
        check(shape: mem, strides: [1, 3, 6, 42], axis: 2, keep: 5)            // column-major
        check(shape: mem, strides: EncoderBuckets.contiguousStrides(mem), axis: 0, keep: 2)
        check(shape: mem, strides: EncoderBuckets.contiguousStrides(mem), axis: 3, keep: 1)
        check(shape: mem, strides: EncoderBuckets.contiguousStrides(mem), axis: 2, keep: 0)
    }

    /// A contiguous prefix along the time axis of (12, 12, Tb, 64) is 144 runs of keep * 64 floats.
    func testCopyPrefixRealShape() {
        let tb = 64, keep = 41, shape = [12, 12, tb, 64]
        let src = (0..<(12 * 12 * tb * 64)).map { Float($0 % 9973) }
        var dst = [Float](repeating: 0, count: 12 * 12 * keep * 64)
        src.withUnsafeBufferPointer { s in
            dst.withUnsafeMutableBufferPointer { d in
                EncoderBuckets.copyPrefix(s.baseAddress!, shape: shape, strides: EncoderBuckets.contiguousStrides(shape),
                                          axis: 2, keep: keep, into: d.baseAddress!)
            }
        }
        for slab in [0, 1, 77, 143] {
            XCTAssertEqual(Array(dst[(slab * keep * 64)..<((slab + 1) * keep * 64)]),
                           Array(src[(slab * tb * 64)..<(slab * tb * 64 + keep * 64)]))
        }
    }
}
