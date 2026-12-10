import Foundation

/// `torch.topk(values, k, largest=True, sorted=True)` on the CPU, including the order it gives
/// equal values (ESPnet's beam search takes its tie-breaking from it).
///
/// PyTorch (`aten/src/ATen/native/TopKImpl.h`) builds `(value, index)` pairs and, when
/// `k * 64 <= n`, runs `std::partial_sort` with `x.value > y.value` (NaN first). Lipflow's top-k
/// calls (pre-beam 6 of V = 5049, beam 4 of B x V) always take that path, so libstdc++'s
/// `partial_sort` (heap select + heap sort) is replayed here exactly: the order of PyTorch on Linux,
/// where the Python reference runs (PyTorch on macOS links libc++, whose heap orders ties
/// differently). Otherwise PyTorch uses `std::nth_element` + `std::sort`, whose tie order is not
/// replayed: that path (only small toy vocabularies) orders ties by index, as `.lowerIndexFirst`.
public enum TopK {
    public enum TieOrder: Sendable {
        /// PyTorch's CPU `topk` (see the type's documentation).
        case torch
        /// Equal values in index order (`reference.py` `top_k`: `argsort(-x, kind="stable")`).
        case lowerIndexFirst
    }

    public static func indices(_ values: UnsafeBufferPointer<Float>, k: Int, ties: TieOrder = .torch) -> [Int] {
        let n = values.count
        let k = min(k, n)
        guard k > 0 else { return [] }
        if ties == .torch && k * 64 <= n { return partialSort(values, k: k) }
        // Selection of the k best by (value descending, index ascending), in one pass.
        var best: [Int] = []
        best.reserveCapacity(k + 1)
        for i in 0..<n {
            if best.count == k && !greater(values[i], values[best[k - 1]]) { continue }
            var pos = best.count
            while pos > 0 && greater(values[i], values[best[pos - 1]]) { pos -= 1 }
            best.insert(i, at: pos)
            if best.count > k { best.removeLast() }
        }
        return best
    }

    public static func indices(_ values: [Float], k: Int, ties: TieOrder = .torch) -> [Int] {
        values.withUnsafeBufferPointer { indices($0, k: k, ties: ties) }
    }

    /// PyTorch's comparator for `largest=True`: NaN counts as the largest value.
    @inline(__always)
    static func greater(_ x: Float, _ y: Float) -> Bool {
        (x.isNaN && !y.isNaN) || x > y
    }

    /// libstdc++ `std::partial_sort(first, first + k, last, comp)`: `__heap_select` then
    /// `__sort_heap`, with `__make_heap`, `__adjust_heap`, `__push_heap` and `__pop_heap` as in
    /// `bits/stl_heap.h` / `bits/stl_algo.h`. Only the first k slots are kept: elements popped out of
    /// the heap are moved past the end, where nothing reads them again.
    static func partialSort(_ values: UnsafeBufferPointer<Float>, k: Int) -> [Int] {
        var heap = Array(0..<k)  // indices into values; heap[i] is "element i" of [first, middle)
        @inline(__always) func comp(_ a: Int, _ b: Int) -> Bool { greater(values[a], values[b]) }

        func pushHeap(_ holeIndex0: Int, _ topIndex: Int, _ value: Int) {
            var holeIndex = holeIndex0
            var parent = (holeIndex - 1) / 2
            while holeIndex > topIndex && comp(heap[parent], value) {
                heap[holeIndex] = heap[parent]
                holeIndex = parent
                parent = (holeIndex - 1) / 2
            }
            heap[holeIndex] = value
        }

        func adjustHeap(_ holeIndex0: Int, _ len: Int, _ value: Int) {
            let topIndex = holeIndex0
            var holeIndex = holeIndex0
            var secondChild = holeIndex
            while secondChild < (len - 1) / 2 {
                secondChild = 2 * (secondChild + 1)
                if comp(heap[secondChild], heap[secondChild - 1]) { secondChild -= 1 }
                heap[holeIndex] = heap[secondChild]
                holeIndex = secondChild
            }
            if len & 1 == 0 && secondChild == (len - 2) / 2 {
                secondChild = 2 * (secondChild + 1)
                heap[holeIndex] = heap[secondChild - 1]
                holeIndex = secondChild - 1
            }
            pushHeap(holeIndex, topIndex, value)
        }

        // __make_heap(first, middle)
        if k >= 2 {
            var parent = (k - 2) / 2
            while true {
                adjustHeap(parent, k, heap[parent])
                if parent == 0 { break }
                parent -= 1
            }
        }
        // __heap_select: an element enters only if strictly "smaller" under comp than the top,
        // i.e. strictly greater in value. __pop_heap(first, middle, i) puts the old top at i.
        for i in k..<values.count where comp(i, heap[0]) {
            adjustHeap(0, k, i)
        }
        // __sort_heap(first, middle)
        var last = k
        while last > 1 {
            last -= 1
            let value = heap[last]
            heap[last] = heap[0]
            adjustHeap(0, last, value)
        }
        return heap
    }
}
