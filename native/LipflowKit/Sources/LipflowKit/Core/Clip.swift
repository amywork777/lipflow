import Foundation

/// A recording in progress: appended to by the camera thread, read by the model thread.
/// Mirrors `lipflow/camera.py` `Recording`.
public final class Clip: @unchecked Sendable {
    private let lock = NSLock()
    private var times: [Double] = []
    private var frames: [GrayFrame] = []
    private var anchors: [Anchors?] = []
    private var mouthOpen: [Double] = []

    public init() {}

    public func append(time: Double, frame: GrayFrame, anchors: Anchors?, mouthOpen: Double) {
        lock.lock()
        defer { lock.unlock() }
        times.append(time)
        frames.append(frame)
        self.anchors.append(anchors)
        self.mouthOpen.append(mouthOpen)
    }

    /// Seconds from the first frame to the last (0 with fewer than two frames).
    public var duration: Double {
        lock.lock()
        defer { lock.unlock() }
        return times.count > 1 ? times[times.count - 1] - times[0] : 0
    }

    /// The fraction of frames with a face.
    public var faceRatio: Double {
        lock.lock()
        defer { lock.unlock() }
        return Double(anchors.lazy.filter { $0 != nil }.count) / Double(max(anchors.count, 1))
    }

    public var count: Int {
        lock.lock()
        defer { lock.unlock() }
        return times.count
    }

    /// The per-frame mouth-open signal (inner-lip gap / mouth width, 0 without a face).
    public var mouthOpenness: [Double] {
        lock.lock()
        defer { lock.unlock() }
        return mouthOpen
    }

    /// A consistent copy of everything appended so far.
    public func snapshot() -> (times: [Double], frames: [GrayFrame], anchors: [Anchors?]) {
        lock.lock()
        defer { lock.unlock() }
        return (times, frames, anchors)
    }
}
