import Foundation

/// Which camera frames go through face tracking (Apple Vision), so slow tracking never costs
/// frames.
///
/// The camera handles each frame on one queue. If a frame's work takes longer than the frame
/// interval, later frames wait or are dropped; dropped frames come back as repeats when the clip
/// is resampled to 25 fps, which hurts accuracy. Vision is most of that work, and on a slow Mac
/// it alone can exceed a frame (Vision took ~200 ms a frame on CI VMs). So:
///
/// - **Stride.** Vision's time per call and the rest of a frame's work are tracked as moving
///   averages. When they don't fit in the frame interval, Vision runs only on every 2nd or 3rd
///   frame, the fewest that fit. The other frames are kept with their own pixels but no anchors,
///   marked untracked: `MouthCrops` interpolates their anchors from the tracked frames around them
///   (they are smoothed over ±6 frames anyway), and the clip checks don't count them as frames
///   without a face.
/// - **Catching up.** A frame that waited over a frame interval for the queue (a backlog after a
///   slow Vision call, or a Mac too slow even for every 3rd frame) skips Vision, so the backlog
///   drains instead of growing. Vision still runs on at least every `maxUntracked + 1`-th frame.
///   The wait is measured against the last frame that found the queue idle: it waited for
///   nothing here, so its delay from capture is the camera's own latency (and any clock offset).
///
/// Not thread-safe: the camera keeps it on its video queue.
public struct FaceTrackingThrottle: Sendable {
    /// Vision on at least every 3rd frame while the camera keeps up.
    public static let maxStride = 3
    /// Never more than this many untracked frames in a row, even when behind.
    public static let maxUntracked = 7
    /// Weight of the newest measurement in the moving averages.
    public static let smoothing = 0.2
    /// Plan for the work to fill at most this share of the frame interval.
    public static let headroom = 0.85
    /// Assumed until frame times show the camera's rate.
    public static let defaultInterval = 1.0 / 30
    /// A frame arriving this long after the last one was done found the queue idle.
    public static let idleGap = 0.001

    /// Vision runs on every `stride`-th frame (1 = every frame).
    public private(set) var stride = 1
    /// Seconds per Vision call (moving average), nil before the first measurement.
    public private(set) var trackingCost: Double?
    /// Seconds of a frame's other work: grey copy, HUD thumbnail (moving average).
    public private(set) var otherCost = 0.0
    /// Seconds between frames (moving average of the capture time steps).
    public private(set) var frameInterval = FaceTrackingThrottle.defaultInterval

    private var untracked = Int.max  // frames since the last tracked one; max: track the next one
    private var lastTime: Double?
    private var onTimeDelay: Double?  // arrival − capture time of the last frame that found the queue idle
    private var lastArrival: Double?
    private var lastDone: Double?
    private var skippedFirstCall = false

    public init() {}

    /// The next frame starts a new recording: track it, whatever the stride.
    public mutating func newRecording() {
        untracked = Int.max
    }

    /// How long a frame arriving at `now` with capture time `time` (same clock, any offset)
    /// waited behind earlier frames on the queue.
    mutating func lateness(time: Double, now: Double) -> Double {
        let delay = now - time
        if onTimeDelay == nil || lastDone.map({ now - $0 > Self.idleGap }) ?? true {
            onTimeDelay = delay
        }
        lastArrival = now
        return max(0, delay - onTimeDelay!)
    }

    /// Call once per frame as it arrives: whether to run face tracking on it. `time` is the
    /// frame's capture time, `now` the current time on the same clock.
    public mutating func shouldTrack(time: Double, now: Double) -> Bool {
        if let lastTime {
            let step = time - lastTime
            if step > 0.005, step < 0.25 { frameInterval += Self.smoothing * (step - frameInterval) }
        }
        lastTime = time
        let late = lateness(time: time, now: now) > frameInterval
        let track: Bool
        if untracked == Int.max || untracked >= Self.maxUntracked {
            track = true
        } else {
            track = !late && untracked + 1 >= stride
        }
        untracked = track ? 0 : untracked + 1
        return track
    }

    /// After a frame's work: `tracking`, Vision's seconds on it (nil if it wasn't tracked), and
    /// `other`, the seconds of everything else done for it.
    public mutating func record(tracking: Double?, other: Double) {
        if let lastArrival { lastDone = lastArrival + max(0, tracking ?? 0) + max(0, other) }
        otherCost += Self.smoothing * (max(0, other) - otherCost)
        if let tracking {
            // The first call loads Vision's model: not what the next ones will cost.
            if !skippedFirstCall {
                skippedFirstCall = true
            } else {
                let t = max(0, tracking)
                trackingCost = trackingCost.map { $0 + Self.smoothing * (t - $0) } ?? t
            }
        }
        stride = Self.stride(tracking: trackingCost ?? 0, other: otherCost, interval: frameInterval, current: stride)
    }

    /// The fewest frames per Vision call that fit the frame interval: Vision's share of every
    /// frame (`tracking / stride`) plus the other work within `headroom` of it. It goes back down
    /// only when the lower stride fits with 20% to spare, so it doesn't flap at the boundary.
    public static func stride(tracking: Double, other: Double, interval: Double, current: Int = 1) -> Int {
        let budget = max(headroom * interval - other, 1e-6)
        func fits(_ k: Int, margin: Double) -> Bool { tracking / Double(k) <= budget * margin }
        let needed = (1...maxStride).first { fits($0, margin: 1) } ?? maxStride
        if needed >= current { return needed }
        // Lower: only as far as fits with room to spare.
        return (needed...current).first { fits($0, margin: 0.8) } ?? current
    }
}
