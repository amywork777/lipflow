#if canImport(CoreML)
import CoreML
import Foundation

/// Conversions between `[Float]` / `[Int32]` (row-major) and `MLMultiArray`, honouring strides:
/// Core ML outputs may be padded (e.g. a row stride larger than the last dimension).
enum MultiArray {
    /// Row-major element strides of `shape`.
    static func contiguousStrides(_ shape: [Int]) -> [Int] {
        var strides = [Int](repeating: 1, count: shape.count)
        var s = 1
        for d in stride(from: shape.count - 1, through: 0, by: -1) {
            strides[d] = s
            s *= shape[d]
        }
        return strides
    }

    /// Calls `body(rowMajorIndex, storageOffset)` for every element, in row-major order.
    static func forEachOffset(shape: [Int], strides: [Int], _ body: (Int, Int) -> Void) {
        let total = shape.reduce(1, *)
        guard total > 0 else { return }
        if shape.isEmpty { body(0, 0); return }
        var index = [Int](repeating: 0, count: shape.count)
        var offset = 0
        let last = shape.count - 1
        var i = 0
        while i < total {
            // innermost dimension in one run
            let inner = shape[last], st = strides[last]
            for k in 0..<inner { body(i + k, offset + k * st) }
            i += inner
            // carry into the outer dimensions
            var d = last - 1
            while d >= 0 {
                index[d] += 1
                offset += strides[d]
                if index[d] < shape[d] { break }
                offset -= strides[d] * shape[d]
                index[d] = 0
                d -= 1
            }
            if d < 0 { break }
        }
    }

    static func float32(_ values: [Float], shape: [Int]) throws -> MLMultiArray {
        let array = try MLMultiArray(shape: shape.map { NSNumber(value: $0) }, dataType: .float32)
        precondition(array.count == values.count, "values do not match the shape")
        array.withUnsafeMutableBufferPointer(ofType: Float.self) { ptr, strides in
            values.withUnsafeBufferPointer { src in
                if strides == contiguousStrides(shape) {
                    ptr.baseAddress!.update(from: src.baseAddress!, count: values.count)
                } else {
                    forEachOffset(shape: shape, strides: strides) { i, o in ptr[o] = src[i] }
                }
            }
        }
        return array
    }

    static func int32(_ values: [Int32], shape: [Int]) throws -> MLMultiArray {
        let array = try MLMultiArray(shape: shape.map { NSNumber(value: $0) }, dataType: .int32)
        precondition(array.count == values.count, "values do not match the shape")
        array.withUnsafeMutableBufferPointer(ofType: Int32.self) { ptr, strides in
            forEachOffset(shape: shape, strides: strides) { i, o in ptr[o] = values[i] }
        }
        return array
    }

    /// A float32 array of `shape` written by `writer` as a contiguous row-major buffer (directly
    /// into the array's storage when it is contiguous, as new arrays are).
    static func float32(shape: [Int], writer: (UnsafeMutableBufferPointer<Float>) -> Void) throws -> MLMultiArray {
        let array = try MLMultiArray(shape: shape.map { NSNumber(value: $0) }, dataType: .float32)
        array.withUnsafeMutableBufferPointer(ofType: Float.self) { ptr, strides in
            if strides == contiguousStrides(shape) {
                writer(UnsafeMutableBufferPointer(rebasing: ptr[0..<array.count]))
            } else {
                var tmp = [Float](repeating: 0, count: array.count)
                tmp.withUnsafeMutableBufferPointer { writer($0) }
                forEachOffset(shape: shape, strides: strides) { i, o in ptr[o] = tmp[i] }
            }
        }
        return array
    }

    /// A float32 array of `shape` filled through `fill(store)`, where `store(index, value)` takes a
    /// row-major index (avoids an intermediate `[Float]` for big inputs).
    static func filledFloat32(shape: [Int], fill: ((Int, Float) -> Void) -> Void) throws -> MLMultiArray {
        let array = try MLMultiArray(shape: shape.map { NSNumber(value: $0) }, dataType: .float32)
        array.withUnsafeMutableBufferPointer(ofType: Float.self) { ptr, strides in
            if strides == contiguousStrides(shape) {
                fill { i, v in ptr[i] = v }
            } else {
                var offsets = [Int](repeating: 0, count: array.count)
                forEachOffset(shape: shape, strides: strides) { i, o in offsets[i] = o }
                fill { i, v in ptr[offsets[i]] = v }
            }
        }
        return array
    }

    /// The elements of `array` in row-major order, as Float.
    static func floats(_ array: MLMultiArray) -> [Float] {
        let shape = array.shape.map { $0.intValue }
        let strides = array.strides.map { $0.intValue }
        var out = [Float](repeating: 0, count: array.count)
        switch array.dataType {
        case .float32:
            array.withUnsafeBufferPointer(ofType: Float.self) { ptr in
                if strides == contiguousStrides(shape) {
                    out.withUnsafeMutableBufferPointer { $0.baseAddress!.update(from: ptr.baseAddress!, count: array.count) }
                } else {
                    forEachOffset(shape: shape, strides: strides) { i, o in out[i] = ptr[o] }
                }
            }
        case .double:
            array.withUnsafeBufferPointer(ofType: Double.self) { ptr in
                forEachOffset(shape: shape, strides: strides) { i, o in out[i] = Float(ptr[o]) }
            }
        default:
            #if arch(arm64)
            // Float16 buffer access needs macOS 15 / iOS 18; older systems take the slow path below.
            if #available(macOS 15.0, iOS 18.0, *), array.dataType == .float16 {
                array.withUnsafeBufferPointer(ofType: Float16.self) { ptr in
                    forEachOffset(shape: shape, strides: strides) { i, o in out[i] = Float(ptr[o]) }
                }
                return out
            }
            #endif
            // slow, but correct for any type: the multi-index subscript
            var index = [Int](repeating: 0, count: shape.count)
            for i in 0..<array.count {
                var r = i
                for d in stride(from: shape.count - 1, through: 0, by: -1) {
                    index[d] = r % shape[d]
                    r /= shape[d]
                }
                out[i] = array[index.map { NSNumber(value: $0) }].floatValue
            }
        }
        return out
    }

    /// A contiguous float32 copy (Core ML outputs fed back as inputs).
    static func contiguousFloat32(_ array: MLMultiArray) throws -> MLMultiArray {
        try float32(floats(array), shape: array.shape.map { $0.intValue })
    }

    /// The first `keep` entries of `array` along `axis`, row-major: one strided copy straight out of a
    /// float32 array's storage (other element types are converted first).
    static func prefix(_ array: MLMultiArray, axis: Int, keep: Int) -> [Float] {
        let shape = array.shape.map { $0.intValue }
        var outShape = shape
        outShape[axis] = keep
        let n = outShape.reduce(1, *)
        if array.dataType == .float32 {
            let strides = array.strides.map { $0.intValue }
            return [Float](unsafeUninitializedCapacity: n) { out, initialized in
                array.withUnsafeBufferPointer(ofType: Float.self) { src in
                    EncoderBuckets.copyPrefix(src.baseAddress!, shape: shape, strides: strides, axis: axis, keep: keep,
                                              into: out.baseAddress!)
                }
                initialized = n
            }
        }
        let all = floats(array)
        return [Float](unsafeUninitializedCapacity: n) { out, initialized in
            all.withUnsafeBufferPointer { src in
                EncoderBuckets.copyPrefix(src.baseAddress!, shape: shape, strides: contiguousStrides(shape), axis: axis,
                                          keep: keep, into: out.baseAddress!)
            }
            initialized = n
        }
    }

    /// The same as a new contiguous float32 array (one copy, from storage to storage, for float32).
    static func prefixArray(_ array: MLMultiArray, axis: Int, keep: Int) throws -> MLMultiArray {
        let shape = array.shape.map { $0.intValue }
        var outShape = shape
        outShape[axis] = keep
        let out = try MLMultiArray(shape: outShape.map { NSNumber(value: $0) }, dataType: .float32)
        var copied = false
        if array.dataType == .float32 {
            let strides = array.strides.map { $0.intValue }
            out.withUnsafeMutableBufferPointer(ofType: Float.self) { dst, dstStrides in
                guard dstStrides == contiguousStrides(outShape) else { return }
                array.withUnsafeBufferPointer(ofType: Float.self) { src in
                    EncoderBuckets.copyPrefix(src.baseAddress!, shape: shape, strides: strides, axis: axis, keep: keep,
                                              into: dst.baseAddress!)
                }
                copied = true
            }
        }
        return copied ? out : try float32(prefix(array, axis: axis, keep: keep), shape: outShape)
    }

    /// Whether every element of a float32 array is finite.
    static func allFinite(_ array: MLMultiArray) -> Bool {
        guard array.dataType == .float32 else { return floats(array).allSatisfy(\.isFinite) }
        let shape = array.shape.map { $0.intValue }, strides = array.strides.map { $0.intValue }
        return array.withUnsafeBufferPointer(ofType: Float.self) { ptr in
            if strides == contiguousStrides(shape) { return UnsafeBufferPointer(rebasing: ptr[0..<array.count]).allSatisfy(\.isFinite) }
            var ok = true
            forEachOffset(shape: shape, strides: strides) { _, o in ok = ok && ptr[o].isFinite }
            return ok
        }
    }
}
#endif
