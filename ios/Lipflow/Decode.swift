import Foundation
import CoreML

enum LipDecode {
    static func indices(_ times: [Double]) -> [Int] {
        guard let first = times.first, let last = times.last else { return [] }
        var indices: [Int] = [], j = 0, k = 0
        while first + Double(k) / 25 <= last + 1e-9 {
            let t = first + Double(k) / 25
            while j < times.count - 1 && times[j] < t { j += 1 }
            indices.append(j); k += 1
        }
        return indices
    }
    static func text(_ ids: [Int], tokens: [String]) -> String {
        var prev = -1, pieces: [String] = []
        for id in ids {
            if id != prev && id != 0 && tokens.indices.contains(id) { pieces.append(tokens[id]) }
            prev = id
        }
        return pieces.joined().replacingOccurrences(of: "▁", with: " ").replacingOccurrences(of: "<eos>", with: "").split(whereSeparator: \.isWhitespace).joined(separator: " ")
    }
    static func tensor(_ crops: Data, count: Int) throws -> MLMultiArray {
        guard count >= 10 && count <= 250 && crops.count == count * 96 * 96 else {
            throw NSError(domain: "Lipflow", code: 1, userInfo: [NSLocalizedDescriptionKey: "Record between 0.4 and 10 seconds."])
        }
        let a = try MLMultiArray(shape: [1,1,NSNumber(value: count),88,88], dataType: .float32)
        let p = a.dataPointer.bindMemory(to: Float.self, capacity: a.count)
        for t in 0..<count { for y in 0..<88 { for x in 0..<88 {
            p[(t*88+y)*88+x] = (Float(crops[(t*96+y+4)*96+x+4])/255 - 0.421)/0.165
        } } }
        return a
    }
}
