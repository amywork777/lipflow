import Foundation
import XCTest
@testable import LipflowAppCore

final class UsageTests: XCTestCase {
    func testOnlyListedEventsAndProperties() {
        XCTAssertNil(Usage.listed("dictation.transcript", ["text": .word("hello")]))
        let cut = Usage.listed("dictation.completed", [
            "words": .int(4), "text": .word("hello"), "cleanup": .word("apple"),
        ])
        XCTAssertEqual(cut, ["words": .int(4), "cleanup": .word("apple")])
        XCTAssertEqual(Usage.listed("app.launched", ["anything": .int(1)]), [:])
    }

    func testWordsNeverCarryTextOrPaths() {
        XCTAssertTrue(Usage.isWord("no_lip_movement"))
        XCTAssertTrue(Usage.isWord("0.1.0"))
        XCTAssertFalse(Usage.isWord("see you tomorrow"))
        XCTAssertFalse(Usage.isWord("/Users/someone/file"))
        XCTAssertFalse(Usage.isWord(String(repeating: "a", count: 41)))
        XCTAssertEqual(Usage.listed("app.error", ["where": .word("a path/like this")]), [:])
    }

    func testNoPropertyCanHoldDictatedText() {
        // Every property is a count, a duration or one word from the app's own vocabulary.
        let allowed: Set<String> = ["from", "to", "trigger", "durationMs", "frames", "words", "cleanup",
                                    "output", "latencyMs", "reason", "where", "code"]
        XCTAssertEqual(Set(Usage.events.values.flatMap { $0 }), allowed)
    }

    func testAvailability() {
        let url = "https://lipflow-usage.example"
        XCTAssertTrue(Usage.available(receiver: url, environment: [:]))
        XCTAssertFalse(Usage.available(receiver: nil, environment: [:]))
        XCTAssertFalse(Usage.available(receiver: "http://insecure.example", environment: [:]))
        XCTAssertFalse(Usage.available(receiver: url, environment: ["DO_NOT_TRACK": "1"]))
        XCTAssertTrue(Usage.available(receiver: url, environment: ["DO_NOT_TRACK": "0"]))
        XCTAssertFalse(Usage.available(receiver: url, environment: ["CI": "true"]))
        XCTAssertFalse(Usage.available(receiver: url, environment: ["LIPFLOW_TELEMETRY": "0"]))
        XCTAssertTrue(Usage.available(receiver: url, environment: ["LIPFLOW_TELEMETRY": "1"]))
    }

    func testNothingRecordedBeforeTheNoticeOrWhenOff() {
        XCTAssertFalse(Usage.shouldRecord(available: true, noticeShown: false, shareUsage: true))
        XCTAssertFalse(Usage.shouldRecord(available: true, noticeShown: true, shareUsage: false))
        XCTAssertFalse(Usage.shouldRecord(available: false, noticeShown: true, shareUsage: true))
        XCTAssertTrue(Usage.shouldRecord(available: true, noticeShown: true, shareUsage: true))
    }

    func testBatchShape() throws {
        let event = Usage.Event(id: "6f9619ff-8b86-4d01-b42d-00cf4fc964ff", name: "dictation.completed",
                                at: Date(timeIntervalSince1970: 0), properties: ["words": .int(3)])
        let data = try XCTUnwrap(Usage.batch(install: "11111111-2222-4333-8444-555555555555", version: "0.1.0",
                                             arch: "arm64", events: [event]))
        let json = try XCTUnwrap(JSONSerialization.jsonObject(with: data) as? [String: Any])
        XCTAssertEqual(Set(json.keys), ["schema", "install", "version", "platform", "arch", "mode", "events"])
        XCTAssertEqual(json["mode"] as? String, "mac-app")
        let row = try XCTUnwrap((json["events"] as? [[String: Any]])?.first)
        XCTAssertEqual(row["event"] as? String, "dictation.completed")
        XCTAssertEqual(row["at"] as? String, "1970-01-01T00:00:00.000Z")
        XCTAssertEqual((row["properties"] as? [String: Any])?["words"] as? Int, 3)
    }

    func testVocabulary() {
        XCTAssertEqual(Usage.reason(forProblem: "No lip movement"), "no_lip_movement")
        XCTAssertEqual(Usage.reason(forProblem: "Can't see your face"), "no_face")
        XCTAssertEqual(Usage.reason(forProblem: "Something new"), "other")
        XCTAssertEqual(Usage.cleanupKind("apple (on-device)"), "apple")
        XCTAssertEqual(Usage.cleanupKind("claude (claude-haiku)"), "claude")
        XCTAssertEqual(Usage.cleanupKind("basic"), "rules")
        XCTAssertEqual(Usage.wordCount("  see you\ntomorrow "), 3)
    }

    func testRetryDelay() {
        XCTAssertEqual(Usage.retryDelay(failures: 1, random: 0), 1)
        XCTAssertEqual(Usage.retryDelay(failures: 1, random: 0.999), 2, accuracy: 0.01)
        XCTAssertEqual(Usage.retryDelay(failures: 20, random: 0), 150)
    }
}
