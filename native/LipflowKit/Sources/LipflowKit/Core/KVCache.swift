import Foundation

/// The self-attention keys/values of a step model (decoder or LM) for a batch of hypotheses.
///
/// The model sees them as the Core ML contract's `self_kv`: `(slices, batch, heads, length, dim)`,
/// float32, row-major, where `slices` is `2 * layers` (K and V of each layer). Internally each step's
/// `new_kv` is kept as one block, with, for every position, the row of that block each current
/// hypothesis descends from: following a hypothesis's ancestry (ESPnet's per-hypothesis
/// `select_state` + the decoder's cache concatenation) costs no copy, and `self_kv` is assembled
/// in a single pass when the model needs it. The blocks live in one append-only buffer shared by
/// the caches derived from each other (each reads only the blocks it knows), so a cache value is
/// cheap to copy but not meant to be shared across threads.
public struct KVCache {
    /// Append-only storage of the blocks.
    private final class Storage {
        var data: [Float] = []
    }
    public let slices: Int, heads: Int, dim: Int
    public private(set) var batch: Int
    /// The number of real (earlier) positions held.
    public var length: Int { blockOffset.count }

    /// Block p, position p's K/V for the hypotheses of step p, `(slices, n_p, heads, 1, dim)`,
    /// starts at storage.data[blockOffset[p]].
    private let storage = Storage()
    private var blockOffset: [Int] = []
    private var blockBatch: [Int] = []
    /// rows[p][b]: the row of blocks[p] that hypothesis b of the current batch uses.
    private var rows: [[Int]] = []

    /// The mask value of a padding slot (`self_mask`).
    public static let paddingMask: Float = -1e4

    /// An empty cache (no earlier positions) for `batch` hypotheses.
    public init(slices: Int, heads: Int, dim: Int, batch: Int = 1) {
        self.slices = slices
        self.heads = heads
        self.dim = dim
        self.batch = batch
    }

    /// The size of one step's `new_kv` for `batch` hypotheses: `(slices, batch, heads, 1, dim)`.
    public func stepCount(batch: Int) -> Int { slices * batch * heads * dim }

    /// The number of floats of `self_kv` as the model receives it (P >= 1, see `modelInput`).
    public var inputCount: Int { slices * batch * heads * max(length, 1) * dim }

    /// What the model receives: `self_kv` with P >= 1 positions and `self_mask` (1, P). An empty
    /// cache becomes one zero padding slot masked with -1e4 (the contract's step 0).
    public func modelInput() -> (kv: [Float], positions: Int, mask: [Float]) {
        var kv = [Float](repeating: 0, count: inputCount)
        kv.withUnsafeMutableBufferPointer { write(into: $0) }
        return (kv, max(length, 1), mask)
    }

    /// `self_mask` for `modelInput`.
    public var mask: [Float] {
        length == 0 ? [KVCache.paddingMask] : [Float](repeating: 0, count: length)
    }

    /// Writes `self_kv` (`inputCount` floats, row-major) into `dst`: the padding slot is zeros.
    public func write(into dst: UnsafeMutableBufferPointer<Float>) {
        precondition(dst.count >= inputCount)
        let P = length
        guard P > 0 else {
            for i in 0..<inputCount { dst[i] = 0 }
            return
        }
        // Each (slice, hypothesis, head) row of the output is P * dim contiguous floats: fill it
        // position by position from the blocks.
        let rowSize = heads * dim
        var rowBase = [Int](repeating: 0, count: batch * P)  // where (b, p) starts in slice 0
        var sliceStride = [Int](repeating: 0, count: P)
        for p in 0..<P {
            sliceStride[p] = blockBatch[p] * rowSize
            for b in 0..<batch { rowBase[b * P + p] = blockOffset[p] + rows[p][b] * rowSize }
        }
        storage.data.withUnsafeBufferPointer { src in
            let out = dst.baseAddress!, inp = src.baseAddress!
            var d = 0
            for l in 0..<slices {
                for b in 0..<batch {
                    for h in 0..<heads {
                        for p in 0..<P {
                            let s = rowBase[b * P + p] + l * sliceStride[p] + h * dim
                            (out + d).update(from: inp + s, count: dim)
                            d += dim
                        }
                    }
                }
            }
        }
    }

    /// The held positions as `(slices, batch, heads, length, dim)` (empty when `length` is 0).
    public var data: [Float] { length == 0 ? [] : modelInput().kv }

    /// The cache of the next step: hypothesis i of the result continues hypothesis `indices[i]` of
    /// this batch; its keys/values are that hypothesis's earlier ones followed by its row of
    /// `newKV` (this step's `new_kv`, `(slices, batch, heads, 1, dim)` for this cache's batch).
    public func appending(_ newKV: [Float], gathering indices: [Int]) -> KVCache {
        precondition(newKV.count == stepCount(batch: batch), "new_kv does not match the batch")
        precondition(indices.allSatisfy { $0 >= 0 && $0 < batch }, "gather index out of range")
        var out = gathering(indices)
        out.blockOffset.append(storage.data.count)
        storage.data.append(contentsOf: newKV)
        out.blockBatch.append(batch)
        out.rows.append(indices)
        return out
    }

    /// Keep only the hypotheses `indices` (no new position).
    public func gathering(_ indices: [Int]) -> KVCache {
        var out = self
        out.batch = indices.count
        out.rows = rows.map { r in indices.map { r[$0] } }
        return out
    }
}
