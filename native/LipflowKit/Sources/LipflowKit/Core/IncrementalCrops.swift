import Foundation

/// The mouth crops of a recording that is still growing, without redoing earlier frames: the crop
/// half of `lipflow/vsr.py` `ClipEncoder`. The live previews and the final read of one recording
/// share one, so each read only computes the frames that arrived since the last one (plus a short
/// tail), instead of every frame of the clip again. The result is byte for byte
/// `MouthCrops.make` on the whole clip.
///
/// A crop depends on its frame and on the interpolated anchors of the frames within
/// `MouthCrops.windowMargin / 2` (6) of it, fewer near the clip's end. So once the clip has 6
/// frames after it, and a face was seen 6 or more frames after it (an anchor after the last face
/// is only a placeholder, copied from that face), it can't change: it is final and kept.
///
/// Keep one per recording, and only ever pass that recording's frames, as they grow. Not
/// thread-safe: use it from one queue (the app's model queue).
public struct IncrementalCrops {
    static let bytes = MouthCrops.crop * MouthCrops.crop

    /// Crops of every resampled frame at the last update: the final ones, then the tail.
    public private(set) var crops: [UInt8] = []
    /// How many leading crops are final.
    public private(set) var finalCount = 0
    /// The resampled source frame of every position the final crops depend on. A later clip whose
    /// resampling doesn't start with these isn't this clip grown (or its times went backwards):
    /// everything is recomputed then.
    private var sources: [Int] = []

    public init() {}

    /// The crops of the clip so far, `T * 96 * 96` bytes with T its 25 fps frame count, exactly
    /// as `MouthCrops.make(times:frames:anchors:)` returns them; nil if no frame has a face yet.
    public mutating func update(times: [Double], frames: [GrayFrame], anchors: [Anchors?]) -> [UInt8]? {
        let n = min(times.count, frames.count, anchors.count)
        guard n > 0 else { return nil }
        let t = times.count == n ? times : Array(times.prefix(n))
        let idx = Resample.indices(times: t, count: n)
        if !idx.starts(with: sources) { self = IncrementalCrops() }
        let resampled = idx.map { anchors[$0] }
        guard let tail = MouthCrops.rois(frames: idx.map { frames[$0] }, anchors: resampled, start: finalCount)
        else { return nil }
        crops.removeSubrange((finalCount * Self.bytes)...)
        crops.append(contentsOf: tail)
        let settled = Resample.settledCount(times: t)
        let nowFinal = IncrementalCrops.finalCount(anchors: Array(resampled.prefix(settled)))
        if nowFinal > finalCount {
            finalCount = nowFinal
            sources = Array(idx.prefix(nowFinal + MouthCrops.windowMargin / 2))
        }
        return crops
    }

    /// `face.final_rois`: how many leading crops of a (resampled) clip can't change as more
    /// frames are appended, given the anchors of its settled frames
    /// (`Resample.settledCount`). Crop i is final when `i + 6` is a settled frame at or before
    /// the last face seen.
    public static func finalCount(anchors: [Anchors?], windowMargin: Int = MouthCrops.windowMargin) -> Int {
        guard let lastSeen = anchors.lastIndex(where: { $0 != nil }) else { return 0 }
        return max(0, min(anchors.count - 1, lastSeen) - windowMargin / 2 + 1)
    }
}
