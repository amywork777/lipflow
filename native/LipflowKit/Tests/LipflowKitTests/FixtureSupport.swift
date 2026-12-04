import Foundation
import XCTest

/// Fixture files live next to this file in `Fixtures/` (written by the `gen_*.py` scripts there, or
/// by `native/export/fixtures.py`). They are read from the source tree, not bundled.
enum Fixtures {
    static let directory = URL(fileURLWithPath: #filePath).deletingLastPathComponent().appendingPathComponent("Fixtures")

    static func url(_ name: String) -> URL { directory.appendingPathComponent(name) }

    static func exists(_ name: String) -> Bool { FileManager.default.fileExists(atPath: url(name).path) }

    /// The parsed JSON of `name`, or nil (the test is then skipped) if the file is absent.
    static func json(_ name: String) throws -> Any? {
        guard exists(name) else { return nil }
        return try JSONSerialization.jsonObject(with: Data(contentsOf: url(name)))
    }

    static func bytes(_ name: String) throws -> [UInt8] {
        [UInt8](try Data(contentsOf: url(name)))
    }
}

/// Loose JSON accessors (fixtures come from Python).
extension Dictionary where Key == String, Value == Any {
    func int(_ k: String) -> Int { (self[k] as? NSNumber)?.intValue ?? 0 }
    func double(_ k: String) -> Double { (self[k] as? NSNumber)?.doubleValue ?? .nan }
    func floats(_ k: String) -> [Float] { (self[k] as? [Any] ?? []).map { Float(($0 as! NSNumber).doubleValue) } }
    func ints(_ k: String) -> [Int] { (self[k] as? [Any] ?? []).map { ($0 as! NSNumber).intValue } }
    func dict(_ k: String) -> [String: Any] { self[k] as? [String: Any] ?? [:] }
    func list(_ k: String) -> [Any] { self[k] as? [Any] ?? [] }
}

func asFloats(_ v: Any) -> [Float] { (v as? [Any] ?? []).map { Float(($0 as! NSNumber).doubleValue) } }
func asInts(_ v: Any) -> [Int] { (v as? [Any] ?? []).map { ($0 as! NSNumber).intValue } }
