import Foundation

/// When to run the next live preview while you hold the key.
///
/// Previews and the final read share the serial model queue, so a preview still encoding when the
/// final read is queued (0.4 s after you let go) holds it up, by at most its encode time − 0.4 s.
/// The pacer starts the next preview no sooner than `max(0.45 s, 2 × the last one's model time)`
/// after the last one started, so after each preview the queue stays free about as long as it
/// took: previews hold it about half the time (a little more as the clip, and its encode, grows),
/// which roughly halves the chance that one is running when the final read comes. With an encode
/// under 0.4 s the final read never waits. It never runs two at once and never starts one after
/// the key is released. The app also drops previews queued before the release (the session
/// clock), and what a preview computes isn't lost: its mouth crops are kept for the final read.
///
/// Not thread-safe: the app keeps it on the main thread.
public struct PreviewPacer: Sendable {
    /// The shortest gap between preview starts (the Python app's `PREVIEW_EVERY`).
    public static let minInterval = ClipCheck.previewEvery
    /// The gap is at least this many times the last preview's model time.
    public static let costFactor = 2.0
    /// A start this close to due counts as due, so a timer ticking every 0.05 s keeps a 0.45 s
    /// cadence despite its jitter.
    public static let slack = 0.02

    /// A preview is queued or running.
    public private(set) var busy = false
    /// The key was released or the dictation cancelled: no more previews.
    public private(set) var released = false
    /// Seconds of model queue time the last preview that ran the model took.
    public private(set) var lastCost = 0.0
    private var lastStart: Double?

    public init() {}

    /// The gap between preview starts.
    public var interval: Double { max(Self.minInterval, Self.costFactor * lastCost) }

    /// Whether to start a preview at `now` (seconds, any monotonic clock). If so, it counts as
    /// busy until `finished`.
    public mutating func begin(at now: Double) -> Bool {
        guard !busy, !released else { return false }
        if let lastStart, now - lastStart < interval - Self.slack { return false }
        busy = true
        lastStart = now
        return true
    }

    /// The preview is done. `cost`: the seconds it held the model queue, or nil when it didn't run
    /// the model (stale, or nothing to read yet).
    public mutating func finished(cost: Double?) {
        busy = false
        if let cost { lastCost = max(0, cost) }
    }

    /// The key was released (the 0.4 s tail follows) or the dictation was cancelled.
    public mutating func release() {
        released = true
    }
}
