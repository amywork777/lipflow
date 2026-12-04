import Foundation
@testable import LipflowAppCore
import XCTest

/// Expected values come from the Python reference (`lipflow/ptt.py`, `lipflow/cleanup.py`, `lipflow/vocab.py`).
final class PushToTalkTests: XCTestCase {
    private enum Event: Equatable {
        case start(Bool), stop, cancel(Bool)
    }

    private func run(_ steps: [(String, Double, Bool)]) -> [Event] {
        var events: [Event] = []
        let ptt = PushToTalkState(onStart: { events.append(.start($0)) },
                                  onStop: { events.append(.stop) },
                                  onCancel: { events.append(.cancel($0)) })
        for (op, time, flag) in steps {
            switch op {
            case "d": ptt.keyDown(at: time)
            case "u": ptt.keyUp(at: time)
            default: ptt.otherKey(isEsc: flag)
            }
        }
        return events
    }

    func testHold() {
        XCTAssertEqual(run([("d", 100, false), ("u", 101, false)]), [.start(false), .stop])
    }

    func testTapCancelsSilently() {
        XCTAssertEqual(run([("d", 100, false), ("u", 100.1, false)]), [.start(false), .cancel(true)])
    }

    func testDoubleTapIsHandsFreeUntilNextTap() {
        XCTAssertEqual(run([("d", 100, false), ("u", 100.1, false), ("d", 100.2, false), ("u", 100.3, false),
                            ("d", 105, false), ("u", 105.1, false)]),
                       [.start(false), .cancel(true), .start(false), .start(true), .stop])
    }

    func testEscCancels() {
        XCTAssertEqual(run([("d", 100, false), ("o", 0, true), ("u", 101, false)]), [.start(false), .cancel(false)])
    }

    func testOtherKeyWhileHeldCancels() {
        XCTAssertEqual(run([("d", 100, false), ("o", 0, false), ("u", 101, false)]), [.start(false), .cancel(false)])
    }

    func testKeyRepeatIgnored() {
        XCTAssertEqual(run([("d", 100, false), ("d", 100.5, false), ("u", 101, false)]), [.start(false), .stop])
    }

    func testSlowTapsAreNotADoubleTap() {
        XCTAssertEqual(run([("d", 100, false), ("u", 100.1, false), ("d", 100.6, false), ("u", 100.7, false)]),
                       [.start(false), .cancel(true), .start(false), .cancel(true)])
    }

    func testEscDuringHandsFree() {
        XCTAssertEqual(run([("d", 100, false), ("u", 100.1, false), ("d", 100.2, false), ("u", 100.3, false),
                            ("o", 0, true), ("d", 103, false), ("u", 104, false)]),
                       [.start(false), .cancel(true), .start(false), .start(true), .cancel(false), .start(false), .stop])
    }
}

final class CleanupTests: XCTestCase {
    func testBasicCleanupMatchesPython() {
        let cases: [(String, String)] = [
            ("WHAT TIME IS IT I THINK", "What time is it I think?"),
            ("HELLO WORLD", "Hello world."),
            ("I THINK ILL GO", "I think ill go."),
            ("I M HERE", "I m here."),
            ("NINETEEN FORTY THREE WAS A YEAR", "1943 was a year."),
            ("TWENTY TWENTY SIX", "2026."),
            ("ELEVEN FILMS AND ONE BOOK", "11 films and one book."),
            ("TWENTY ONE PILOTS", "21 pilots."),
            ("CAN WE MEET AT FOUR THIRTY", "Can we meet at four 30?"),
            ("  ", ""),
            ("ten", "10."),
            ("fifty two cards", "52 cards."),
            ("i'm sure i'll do it", "I'm sure I'll do it."),
            ("HOW ARE YOU", "How are you?"),
            ("DID IT WORK", "Did it work?"),
            ("IS THIS OK.", "Is this ok."),
            ("TWELVE", "12."),
            ("ninety nine", "99."),
            ("twenty", "20."),
            ("forty forty", "40 40."),
        ]
        for (input, expected) in cases {
            XCTAssertEqual(TextRules.basicCleanup(input), expected, input)
        }
    }

    func testWithinGuesses() {
        XCTAssertTrue(TextRules.withinGuesses("Hi Priya, can we meet at 4:30?",
                                              candidates: ["HI PRIYA CAN WE MEET AT FOUR THIRTY"],
                                              strict: false, maxEdits: 1))
        XCTAssertFalse(TextRules.withinGuesses("I think the plan is ready.", candidates: ["I THINK THE BRAN IS READY"],
                                               strict: false, maxEdits: 1))
        XCTAssertTrue(TextRules.withinGuesses("I think the plan is ready.",
                                              candidates: ["I THINK THE BRAN IS READY", "I THINK THE PLAN IS READY"],
                                              strict: false, maxEdits: 1))
        XCTAssertFalse(TextRules.withinGuesses("I think the plan is ready to go.",
                                               candidates: ["I THINK THE BRAN IS READY", "I THINK THE PLAN IS READY"],
                                               strict: false, maxEdits: 1))
    }

    func testFixCaseAndUpper() {
        XCTAssertEqual(TextRules.fixCase("i think i'm ok"), "I think I'm ok")
        XCTAssertTrue(TextRules.isAllUpper("HELLO WORLD"))
        XCTAssertFalse(TextRules.isAllUpper("Hello"))
        XCTAssertFalse(TextRules.isAllUpper("123"))
        XCTAssertEqual(TextRules.firstLine(of: "<think>hmm</think>\nHello there.\nMore"), "Hello there.")
    }

    func testVocab() {
        XCTAssertEqual(Vocab.parse(Vocab.template), ["Lipflow"])
        XCTAssertEqual(Vocab.rerank(["SEE MIGUEL", "SEE PRIYA SOON", "PRIYA"], words: ["Priya"]),
                       ["SEE PRIYA SOON", "PRIYA", "SEE MIGUEL"])
        XCTAssertEqual(Vocab.applyCase("ask priya about lipflow", words: ["Priya", "Lipflow"]),
                       "ask Priya about Lipflow")
        XCTAssertEqual(TextRules.prepare(["A", " ", "A", "B PRIYA"], words: ["Priya"]), ["B PRIYA", "A"])
    }

    func testPrompts() {
        let prompt = Prompts.user(candidates: ["HELLO WORLD", "YELLOW WORLD"], context: "Hi.", words: ["Lipflow"])
        XCTAssertEqual(prompt, """
            Names and terms the user often says (prefer these when a mis-read looks like one): Lipflow

            Text the user dictated just before this (for context only, don't repeat it):
            Hi.

            Candidates:
            1. HELLO WORLD
            2. YELLOW WORLD
            """)
        XCTAssertEqual(Prompts.smallUser(candidates: ["HI PRIA"], words: ["Priya"]), "names: Priya\nguesses:\n- hi pria")
    }

    func testBackendChoice() {
        XCTAssertEqual(CleanupBackend.resolve(.automatic, appleAvailable: true, hasClaudeKey: true), .apple)
        XCTAssertEqual(CleanupBackend.resolve(.automatic, appleAvailable: false, hasClaudeKey: true), .claude)
        XCTAssertEqual(CleanupBackend.resolve(.automatic, appleAvailable: false, hasClaudeKey: false), .basic)
        XCTAssertEqual(CleanupBackend.resolve(.claude, appleAvailable: true, hasClaudeKey: false), .basic)
        XCTAssertEqual(CleanupBackend.resolve(.off, appleAvailable: true, hasClaudeKey: true), .basic)
    }

    func testClaudeRequestAndResponse() throws {
        let body = try XCTUnwrap(JSONSerialization.jsonObject(with: ClaudeAPI.body(system: "S", prompt: "P")) as? [String: Any])
        XCTAssertEqual(body["model"] as? String, "claude-opus-5-5")
        XCTAssertEqual(body["max_tokens"] as? Int, 1024)
        XCTAssertEqual(body["fallbacks"] as? String, "default")
        XCTAssertEqual((body["output_config"] as? [String: String])?["effort"], "low")
        XCTAssertNil(body["temperature"])
        XCTAssertNil(body["thinking"])
        XCTAssertEqual(ClaudeAPI.headers(apiKey: "k")["anthropic-beta"], "server-side-fallback-2026-07-01")

        let ok = Data(#"{"stop_reason":"end_turn","content":[{"type":"thinking","thinking":""},{"type":"text","text":" Hello world. "}]}"#.utf8)
        XCTAssertEqual(ClaudeAPI.text(fromResponse: ok), "Hello world.")
        let refused = Data(#"{"stop_reason":"refusal","content":[{"type":"text","text":"No"}]}"#.utf8)
        XCTAssertNil(ClaudeAPI.text(fromResponse: refused))
        XCTAssertNil(ClaudeAPI.text(fromResponse: Data("not json".utf8)))
    }
}

final class ClipAndRecordTests: XCTestCase {
    func testClipProblems() {
        XCTAssertEqual(ClipCheck.problem(duration: 0.5, frames: 20, faceRatio: 1, mouthOpen: [0.1, 0.2])?.title, "Too short")
        XCTAssertEqual(ClipCheck.problem(duration: 1, frames: 30, faceRatio: 0.3, mouthOpen: [0.1, 0.2])?.title,
                       "Can't see your face")
        XCTAssertEqual(ClipCheck.problem(duration: 1, frames: 30, faceRatio: 1, mouthOpen: [0.1, 0.1, 0.1])?.title,
                       "No lip movement")
        XCTAssertNil(ClipCheck.problem(duration: 1, frames: 30, faceRatio: 1, mouthOpen: [0.05, 0.1, 0.2, 0.08]))
    }

    func testMouthThumbnailIsMirrored() {
        // 100x100 BGRA: black on the left half, white on the right half.
        var bgra = [UInt8](repeating: 0, count: 100 * 100 * 4)
        for y in 0..<100 {
            for x in 50..<100 {
                for c in 0..<4 { bgra[(y * 100 + x) * 4 + c] = 255 }
            }
        }
        let lips: [SIMD2<Double>] = [SIMD2(40, 48), SIMD2(60, 48), SIMD2(60, 52), SIMD2(40, 52)]
        let thumb = bgra.withUnsafeBytes { buffer in
            MouthThumbnail.render(bgra: buffer.baseAddress!, bytesPerRow: 400, width: 100, height: 100, lips: lips)
        }
        XCTAssertTrue(thumb.hasFace)
        XCTAssertEqual(thumb.bgra.count, MouthThumbnail.width * MouthThumbnail.height * 4)
        let row = 75 * MouthThumbnail.width
        XCTAssertEqual(thumb.bgra[row * 4], 255)                              // left edge shows the right side
        XCTAssertEqual(thumb.bgra[(row + MouthThumbnail.width - 1) * 4], 0)   // right edge shows the left side
        XCTAssertEqual(thumb.lips[0].x, 239 - 8 * 240 / 36.0, accuracy: 1e-9)
        XCTAssertEqual(thumb.lips[0].y, (48 - 38.75) * 240 / 36.0, accuracy: 1e-9)

        let noFace = bgra.withUnsafeBytes { buffer in
            MouthThumbnail.render(bgra: buffer.baseAddress!, bytesPerRow: 400, width: 100, height: 100, lips: nil)
        }
        XCTAssertFalse(noFace.hasFace)
        XCTAssertTrue(noFace.lips.isEmpty)
        XCTAssertEqual(noFace.bgra[3], 255)
    }

    func testNPYHeader() {
        let data = NPY.uint8([UInt8](repeating: 7, count: 2 * 96 * 96), shape: [2, 96, 96])
        XCTAssertEqual(Array(data.prefix(6)), [0x93] + Array("NUMPY".utf8))
        let headerLength = Int(data[8]) | Int(data[9]) << 8
        XCTAssertEqual((10 + headerLength) % 64, 0)
        XCTAssertEqual(data.count, 10 + headerLength + 2 * 96 * 96)
        let header = String(decoding: data[10..<(10 + headerLength)], as: UTF8.self)
        XCTAssertTrue(header.hasPrefix("{'descr': '|u1', 'fortran_order': False, 'shape': (2, 96, 96), }"))
        XCTAssertTrue(header.hasSuffix("\n"))
    }

    func testHistoryLine() throws {
        let entry = HistoryEntry(date: Date(timeIntervalSince1970: 0), seconds: 1.234, raw: ["HELLO WORLD"],
                                 text: "Hello world.", latency: 0.987, cleanup: "basic")
        let line = try XCTUnwrap(entry.jsonLine())
        let decoded = try JSONDecoder().decode(HistoryEntry.self, from: Data(line.utf8))
        XCTAssertEqual(decoded.seconds, 1.23)
        XCTAssertEqual(decoded.latency, 0.99)
        XCTAssertEqual(decoded.raw, ["HELLO WORLD"])
        XCTAssertEqual(HistoryEntry.timestamp(Date(timeIntervalSince1970: 0), timeZone: TimeZone(identifier: "UTC")!),
                       "1970-01-01T00:00:00")
    }
}
