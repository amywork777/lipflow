import Foundation

public enum Resample {
    /// The model's frame rate.
    public static let modelFPS = 25.0

    /// Indices that turn a variable-rate capture into a steady 25 fps sequence.
    ///
    /// Mirrors `lipflow/vsr.py` `LipReader.resample`:
    /// `clip(searchsorted(t, arange(t[0], t[-1] + 1e-9, 1/25)), 0, n - 1)`, including numpy's
    /// `arange` arithmetic (length `ceil((stop - start) / step)`, values `start + i * delta` with
    /// `delta = (start + step) - start`).
    public static func indices(times: [Double], count: Int? = nil) -> [Int] {
        let n = count ?? times.count
        guard n > 0, !times.isEmpty else { return [] }
        let start = times[0], stop = times[times.count - 1] + 1e-9, step = 1.0 / modelFPS
        let length = max(0, Int(((stop - start) / step).rounded(.up)))
        guard length > 0 else { return [] }
        let delta = (start + step) - start  // numpy DOUBLE_fill
        var out: [Int] = []
        out.reserveCapacity(length)
        for i in 0..<length {
            let g = i == 0 ? start : (i == 1 ? start + step : start + Double(i) * delta)
            out.append(min(lowerBound(times, g), n - 1))
        }
        return out
    }

    /// numpy `searchsorted(a, v, side="left")` on a sorted array.
    static func lowerBound(_ a: [Double], _ v: Double) -> Int {
        var lo = 0, hi = a.count
        while lo < hi {
            let mid = (lo + hi) / 2
            if a[mid] < v { lo = mid + 1 } else { hi = mid }
        }
        return lo
    }
}
