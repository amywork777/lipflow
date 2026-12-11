import Foundation

/// A recording in progress: appended to by the camera thread, read by the model thread.
/// Mirrors `lipflow/camera.py` `Recording`.
///
/// A frame can be kept without looking for a face in it (`tracked: false`), when face tracking is
/// slower than the camera: its anchors are nil, so `MouthCrops` interpolates them from the
/// tracked frames around it, but it doesn't count as a frame without a face.
public final class Clip: @unchecked Sendable {
    private let lock = NSLock()
    private var times: [Double] = []
    private var frames: [GrayFrame] = []
    private var anchors: [Anchors?] = []
    private var mouthOpen: [Double] = []
    private var trackedFrames = 0
    private var faceFrames = 0

    public init() {}

    /// `tracked`: whether face tracking ran on this frame. An untracked frame has no anchors and
    /// no mouth-open value (pass nil and 0).
    public func append(time: Double, frame: GrayFrame, anchors: Anchors?, mouthOpen: Double, tracked: Bool = true) {
        precondition(tracked || anchors == nil, "an untracked frame has no anchors")
        lock.lock()
        defer { lock.unlock() }
        times.append(time)
        frames.append(frame)
        self.anchors.append(anchors)
        self.mouthOpen.append(mouthOpen)
        if tracked { trackedFrames += 1 }
        if anchors != nil { faceFrames += 1 }
    }

    /// Seconds from the first frame to the last (0 with fewer than two frames).
    public var duration: Double {
        lock.lock()
        defer { lock.unlock() }
        return times.count > 1 ? times[times.count - 1] - times[0] : 0
    }

    /// The fraction of tracked frames with a face (`Recording.face_ratio`, which tracks every
    /// frame). Untracked frames count neither way.
    public var faceRatio: Double {
        lock.lock()
        defer { lock.unlock() }
        return Double(faceFrames) / Double(max(trackedFrames, 1))
    }

    /// How many frames went through face tracking.
    public var trackedCount: Int {
        lock.lock()
        defer { lock.unlock() }
        return trackedFrames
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
