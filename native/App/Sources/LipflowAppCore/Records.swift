import Foundation

/// Timings and clip checks, from `lipflow/dictation.py`.
public enum ClipCheck {
    public static let minSeconds = 0.6
    public static let maxSeconds = 60.0
    /// Live preview cadence while you hold the key.
    public static let previewEvery = 0.45
    /// Keep filming after release: the last word needs the frames after it.
    public static let tailSeconds = 0.4
    /// Dictations this close together get a separating space.
    public static let joinWindow = 45.0
    public static let minFrames = 12
    public static let minFaceRatio = 0.4
    public static let minLipMotion = 0.012
    /// Frames before a preview is worth running.
    public static let previewMinFrames = 15

    public struct Problem: Equatable, Sendable {
        public let title: String
        public let advice: String

        public init(title: String, advice: String) {
            self.title = title
            self.advice = advice
        }
    }

    /// Why a recording can't be read, or nil if it's fine (`clip_problem`).
    public static func problem(duration: Double, frames: Int, faceRatio: Double, mouthOpen: [Double]) -> Problem? {
        if duration < minSeconds || frames < minFrames {
            return Problem(title: "Too short", advice: "Hold the key while you mouth the words")
        }
        if faceRatio < minFaceRatio {
            return Problem(title: "Can't see your face", advice: "Face the camera with your mouth in view")
        }
        let moving = mouthOpen.filter { $0 > 0 }
        if standardDeviation(moving.isEmpty ? [0] : moving) < minLipMotion {
            return Problem(title: "No lip movement", advice: "Mouth the words clearly — no sound needed")
        }
        return nil
    }

    /// Population standard deviation, like numpy's default.
    static func standardDeviation(_ xs: [Double]) -> Double {
        guard !xs.isEmpty else { return 0 }
        let mean = xs.reduce(0, +) / Double(xs.count)
        let variance = xs.reduce(0) { $0 + ($1 - mean) * ($1 - mean) } / Double(xs.count)
        return variance.squareRoot()
    }
}

/// One line of history.jsonl, the same fields as the Python app writes.
public struct HistoryEntry: Codable, Equatable, Sendable {
    public var at: String
    public var seconds: Double
    public var raw: [String]
    public var text: String
    public var latency: Double
    public var cleanup: String

    public init(date: Date, seconds: Double, raw: [String], text: String, latency: Double, cleanup: String) {
        self.at = HistoryEntry.timestamp(date)
        self.seconds = HistoryEntry.round2(seconds)
        self.raw = raw
        self.text = text
        self.latency = HistoryEntry.round2(latency)
        self.cleanup = cleanup
    }

    /// Local time, `%Y-%m-%dT%H:%M:%S` as in Python.
    public static func timestamp(_ date: Date, timeZone: TimeZone = .current) -> String {
        let f = DateFormatter()
        f.locale = Locale(identifier: "en_US_POSIX")
        f.timeZone = timeZone
        f.dateFormat = "yyyy-MM-dd'T'HH:mm:ss"
        return f.string(from: date)
    }

    static func round2(_ x: Double) -> Double { (x * 100).rounded() / 100 }

    /// The JSON line, without the trailing newline.
    public func jsonLine() -> String? {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.withoutEscapingSlashes]
        guard let data = try? encoder.encode(self) else { return nil }
        return String(data: data, encoding: .utf8)
    }
}

/// A minimal .npy writer, so kept clips open with `numpy.load` like the Python app's.
public enum NPY {
    /// uint8 array of the given shape (C order), format version 1.0.
    public static func uint8(_ values: [UInt8], shape: [Int]) -> Data {
        let dims = shape.map(String.init).joined(separator: ", ") + (shape.count == 1 ? "," : "")
        var header = "{'descr': '|u1', 'fortran_order': False, 'shape': (\(dims)), }"
        // magic (6) + version (2) + header length (2) + header + "\n" must be a multiple of 64
        let unpadded = 10 + header.utf8.count + 1
        header += String(repeating: " ", count: (64 - unpadded % 64) % 64) + "\n"
        var data = Data([0x93])
        data.append(contentsOf: Array("NUMPY".utf8))
        data.append(contentsOf: [1, 0])
        let length = UInt16(header.utf8.count)
        data.append(contentsOf: [UInt8(length & 0xFF), UInt8(length >> 8)])
        data.append(contentsOf: Array(header.utf8))
        data.append(contentsOf: values)
        return data
    }
}
