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
        let length = gridLength(times)
        var out: [Int] = []
        out.reserveCapacity(length)
        for i in 0..<length {
            out.append(min(lowerBound(times, gridTime(i, start: times[0])), n - 1))
        }
        return out
    }

    /// How many leading entries of `indices(times:)` stay the same however many frames are
    /// appended later (with times that don't go backwards). The grid only depends on `times[0]`
    /// and grows at the end, and a grid time at or before the last frame finds the same frame
    /// once more frames follow. So that is every entry, except a last grid time that falls after
    /// the last frame (by less than the 1e-9 numpy's `arange` stop adds): it is clamped to the
    /// last frame for now and moves to the next frame once one arrives.
    public static func settledCount(times: [Double]) -> Int {
        let length = gridLength(times)
        guard length > 0 else { return 0 }
        return gridTime(length - 1, start: times[0]) <= times[times.count - 1] ? length : length - 1
    }

    /// `len(arange(t[0], t[-1] + 1e-9, 1/25))`: `ceil((stop - start) / step)`.
    static func gridLength(_ times: [Double]) -> Int {
        guard let start = times.first, let last = times.last else { return 0 }
        let stop = last + 1e-9, step = 1.0 / modelFPS
        return max(0, Int(((stop - start) / step).rounded(.up)))
    }

    /// The i-th grid time of numpy's `arange(start, …, 1/25)`: `start`, `start + step`, then
    /// `start + i * delta` with `delta = (start + step) - start` (DOUBLE_fill).
    static func gridTime(_ i: Int, start: Double) -> Double {
        let step = 1.0 / modelFPS
        switch i {
        case 0: return start
        case 1: return start + step
        default: return start + Double(i) * ((start + step) - start)
        }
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

/// Which frames of a video make a benchmark clip, and their timestamps: `lipflow/offline.py`
/// `load_clip` (OpenCV/FFmpeg). Seeking to `start` lands on frame `(int)(start * fps + 0.5)`
/// (`CvCapture_FFMPEG::seek`); clip frame i gets the time `start + i / fps`, and frames are kept
/// while that time is <= `end`.
public struct VideoClipTiming: Sendable {
    public let fps: Double, start: Double, end: Double

    public init(fps: Double, start: Double, end: Double) {
        self.fps = fps
        self.start = start
        self.end = end
    }

    /// The index (from the video's first frame) of the clip's first frame.
    public var firstFrame: Int { Int((start * fps + 0.5).rounded(.down)) }

    public func time(ofClipFrame i: Int) -> Double { start + Double(i) / fps }

    /// The number of frames `load_clip` keeps (if the video is long enough).
    public var frameCount: Int {
        var i = 0
        while time(ofClipFrame: i) <= end { i += 1 }
        return i
    }
}
