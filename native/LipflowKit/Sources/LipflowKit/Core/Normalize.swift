import Foundation

/// The encoder's input tensor. Mirrors `lipflow/vsr.py` `LipReader.to_tensor`.
public enum Normalize {
    public static let size = 88
    public static let mean: Float = 0.421
    public static let std: Float = 0.165

    /// `count` 96x96 uint8 crops -> `count * 88 * 88` floats: the centre 88x88 crop of each,
    /// `(x / 255 - 0.421) / 0.165` in float32 (the layout of the (1, 1, T, 88, 88) input).
    public static func frames(_ crops: [UInt8], count: Int, side: Int = MouthCrops.crop) -> [Float] {
        var out = [Float](repeating: 0, count: count * size * size)
        fill(crops, count: count, side: side) { i, v in out[i] = v }
        return out
    }

    /// The encoder's padded input: `count` crops as above, then 0.0 up to `frames` frames, as
    /// `frames * 88 * 88` values written through `store(index, value)`. 0.0 in the normalised input is
    /// the encoder's own zero padding (see `EncoderBuckets`).
    public static func fill(_ crops: [UInt8], count: Int, paddedTo frames: Int, side: Int = MouthCrops.crop,
                            store: (Int, Float) -> Void) {
        precondition(frames >= count, "the padded length is shorter than the clip")
        fill(crops, count: count, side: side, store: store)
        for k in (count * size * size)..<(frames * size * size) { store(k, 0) }
    }

    /// The same, written through `store(index, value)` (e.g. straight into a Core ML buffer).
    public static func fill(_ crops: [UInt8], count: Int, side: Int = MouthCrops.crop, store: (Int, Float) -> Void) {
        precondition(crops.count >= count * side * side, "crops holds fewer than count frames")
        let o = (side - size) / 2
        var lut = [Float](repeating: 0, count: 256)
        for v in 0..<256 { lut[v] = (Float(v) / 255 - mean) / std }
        crops.withUnsafeBufferPointer { src in
            var k = 0
            for t in 0..<count {
                let base = t * side * side
                for y in 0..<size {
                    let row = base + (y + o) * side + o
                    for x in 0..<size {
                        store(k, lut[Int(src[row + x])])
                        k += 1
                    }
                }
            }
        }
    }
}
