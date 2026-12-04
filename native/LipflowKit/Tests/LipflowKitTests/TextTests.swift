import XCTest
@testable import LipflowKit

final class TokensTests: XCTestCase {
    let tokens = Tokens(["<blank>", "<unk>", "'", "\u{2581}HELLO", "\u{2581}WORLD", "S", "\u{2581}IT", "<eos>"])

    func testIndices() {
        XCTAssertEqual(tokens.count, 8)
        XCTAssertEqual(tokens.blank, 0)
        XCTAssertEqual(tokens.sos, 7)
        XCTAssertEqual(tokens.eos, 7)
    }

    func testTextOfAHypothesis() {
        // yseq = [sos, ..., eos], as the beam search returns it
        XCTAssertEqual(tokens.text(for: [7, 3, 4, 5, 7]), "HELLO WORLDS")
        XCTAssertEqual(tokens.text(for: [7, 6, 2, 5, 7]), "IT'S")
        XCTAssertEqual(tokens.text(for: [7, 7]), "")
        XCTAssertEqual(tokens.text(for: [3, 1, 4]), "HELLO<unk> WORLD")
        XCTAssertEqual(tokens.text(for: [7, 3, 7, 4]), "HELLO")  // stops at eos
    }

    func testCleanMatchesPython() {
        // lipflow/vsr.py _clean after parse_hypothesis
        XCTAssertEqual(Tokens.clean("\u{2581}A\u{2581}\u{2581}B<eos>"), "A B")
        XCTAssertEqual(Tokens.clean("  X<space>Y\t\u{2581}Z  "), "X Y Z")
        XCTAssertEqual(Tokens.clean("<eos>"), "")
    }

    func testParseFile() throws {
        let t = try Tokens(text: "<blank>\n<unk> 1\n\u{2581}A 2\r\nB\n<eos>\n\n")
        XCTAssertEqual(t.list, ["<blank>", "<unk>", "\u{2581}A", "B", "<eos>"])
        XCTAssertEqual(t.eos, 4)
        XCTAssertThrowsError(try Tokens(text: "<blank>\n\n<eos>\n"))
    }

    /// `native/export/fixtures.py`'s tokens_text.json: {"vocab": {id: token} (the ids used), "sos",
    /// "eos", "cases": [{"ids", "text"}]} with the real units (a missing file skips the test).
    func testTokensTextFixture() throws {
        guard let root = try Fixtures.json("tokens_text.json") as? [String: Any] else {
            throw XCTSkip("no tokens_text.json (native/export/fixtures.py)")
        }
        let eos = root.int("eos")
        var list = (0...eos).map { "<unused\($0)>" }
        for (k, v) in root.dict("vocab") { list[Int(k)!] = v as! String }
        let tokens = Tokens(list)
        XCTAssertEqual(tokens.sos, root.int("sos"))
        var n = 0
        for case let c as [String: Any] in root.list("cases") {
            XCTAssertEqual(tokens.text(for: c.ints("ids")), c["text"] as? String)
            n += 1
        }
        XCTAssertGreaterThan(n, 0)
    }

    /// The app's vocabulary, built like `lipflow/vsr.py`: <blank>, the units, <eos>.
    func testRepoVocabulary() throws {
        let units = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
            .deletingLastPathComponent().deletingLastPathComponent()
            .appendingPathComponent("lipflow/unigram5000_units.txt")
        guard FileManager.default.fileExists(atPath: units.path) else { throw XCTSkip("no \(units.path)") }
        let body = try Tokens(contentsOf: units)
        let tokens = Tokens(["<blank>"] + body.list + ["<eos>"])
        XCTAssertEqual(tokens.count, 5049)
        XCTAssertEqual(tokens.eos, 5048)
        XCTAssertEqual(tokens.list[1], "<unk>")
        let ids = ["\u{2581}HAVE", "\u{2581}A", "\u{2581}GREAT", "\u{2581}WEEK"].map { tokens.list.firstIndex(of: $0)! }
        XCTAssertEqual(tokens.text(for: [5048] + ids + [5048]), "HAVE A GREAT WEEK")
    }
}

final class CTCGreedyTests: XCTestCase {
    func testCollapse() {
        XCTAssertEqual(CTCGreedy.collapse([0, 3, 3, 0, 3, 4, 4, 0, 0, 5]), [3, 3, 4, 5])
        XCTAssertEqual(CTCGreedy.collapse([0, 0]), [])
        XCTAssertEqual(CTCGreedy.collapse([2, 2, 2]), [2])
    }

    func testBestPathTakesFirstMaximum() {
        let logp: [Float] = [-1, -0.5, -0.5,  // tie -> index 1
                             -3, -2, -0.1]
        XCTAssertEqual(CTCGreedy.bestPath(logp: logp, frames: 2, vocab: 3), [1, 2])
    }

    func testDecode() {
        let tokens = Tokens(["<blank>", "\u{2581}HI", "\u{2581}THERE", "<eos>"])
        // frames: HI HI eos blank THERE THERE: the eos label is dropped, as LipReader.greedy does
        let path = [1, 1, 3, 0, 2, 2]
        var logp = [Float](repeating: -9, count: path.count * 4)
        for (t, v) in path.enumerated() { logp[t * 4 + v] = -0.01 }
        XCTAssertEqual(CTCGreedy.decode(logp: logp, frames: path.count, tokens: tokens), "HI THERE")
    }
}

final class WordErrorRateTests: XCTestCase {
    func testWords() {
        XCTAssertEqual(WordErrorRate.words("Hello, WORLD! it's 42x"), ["hello", "world", "it's", "42x"])
    }

    func testErrors() {
        XCTAssertEqual(WordErrorRate.errors(hypothesis: "THE CAT SAT", reference: "THE CAT SAT").errors, 0)
        let e = WordErrorRate.errors(hypothesis: "THE BAT SAT DOWN", reference: "THE CAT SAT")
        XCTAssertEqual(e.errors, 2)
        XCTAssertEqual(e.words, 3)
        XCTAssertEqual(WordErrorRate.errors(hypothesis: "", reference: "A B C").errors, 3)
        XCTAssertEqual(WordErrorRate.errors(hypothesis: "A B C", reference: "").errors, 3)
    }
}

final class ResampleTests: XCTestCase {
    func testSteadyThirtyFPS() {
        let times = (0..<31).map { Double($0) / 30 }
        let idx = Resample.indices(times: times)
        // grid 0, 0.04, ... 1.0 -> 26 frames; searchsorted(side=left)
        XCTAssertEqual(idx.count, 26)
        XCTAssertEqual(Array(idx.prefix(6)), [0, 2, 3, 4, 5, 6])
        XCTAssertEqual(idx.last, 30)
    }

    func testEdgeCases() {
        XCTAssertEqual(Resample.indices(times: []), [])
        XCTAssertEqual(Resample.indices(times: [5.0]), [0])
        // a gap: frames repeat
        XCTAssertEqual(Resample.indices(times: [0, 0.2]), [0, 1, 1, 1, 1, 1])
    }

    /// `offline.load_clip` on the first benchmark sentence: 29.97 fps, 12.078 s to 20.419 s starts at
    /// frame 362 (checked against OpenCV) and keeps 250 frames, which resample to 208.
    func testVideoClipTiming() {
        let c = VideoClipTiming(fps: 29.97, start: 12.078, end: 20.419)
        XCTAssertEqual(c.firstFrame, 362)
        XCTAssertEqual(c.frameCount, 250)
        XCTAssertEqual(Resample.indices(times: (0..<c.frameCount).map { c.time(ofClipFrame: $0) }).count, 208)
    }

    func testMatchesPythonFixture() throws {
        guard let root = try Fixtures.json("crops.json") as? [String: Any] else { throw XCTSkip("no crops.json") }
        var checked = 0
        for case let c as [String: Any] in root.list("cases") where c["times"] != nil {
            let times = (c["times"] as! [Any]).map { ($0 as! NSNumber).doubleValue }
            XCTAssertEqual(Resample.indices(times: times), c.ints("indices"))
            checked += 1
        }
        XCTAssertGreaterThan(checked, 0)
    }
}

final class NormalizeTests: XCTestCase {
    func testCentreCropAndScale() {
        var crop = [UInt8](repeating: 0, count: 2 * 96 * 96)
        crop[4 * 96 + 4] = 255  // first pixel of the centre 88x88 of frame 0
        crop[96 * 96 + 91 * 96 + 91] = 51  // last pixel of the centre of frame 1
        let x = Normalize.frames(crop, count: 2)
        XCTAssertEqual(x.count, 2 * 88 * 88)
        XCTAssertEqual(x[0], (1 - 0.421) / 0.165, accuracy: 1e-6)
        XCTAssertEqual(x[1], (0 - 0.421) / 0.165, accuracy: 1e-6)
        XCTAssertEqual(x[2 * 88 * 88 - 1], (0.2 - 0.421) / 0.165, accuracy: 1e-6)
        // float32 like torch: (x / 255 - 0.421) / 0.165
        XCTAssertEqual(x[0], (Float(255) / 255 - Float(0.421)) / Float(0.165))
    }
}

final class ClipTests: XCTestCase {
    func testAppendAndSnapshot() {
        let clip = Clip()
        XCTAssertEqual(clip.duration, 0)
        XCTAssertEqual(clip.faceRatio, 0)
        let frame = GrayFrame(width: 2, height: 1, pixels: [1, 2], originX: 5, originY: 6)
        let a = Anchors(rightEye: [1, 2], leftEye: [3, 4], noseBase: [5, 6], mouth: [7, 8])
        clip.append(time: 10.0, frame: frame, anchors: a, mouthOpen: 0.1)
        clip.append(time: 10.5, frame: frame, anchors: nil, mouthOpen: 0)
        XCTAssertEqual(clip.duration, 0.5)
        XCTAssertEqual(clip.faceRatio, 0.5)
        let s = clip.snapshot()
        XCTAssertEqual(s.times, [10.0, 10.5])
        XCTAssertEqual(s.frames.count, 2)
        XCTAssertEqual(s.anchors, [a, nil])
    }

    func testConcurrentAppends() {
        let clip = Clip()
        let frame = GrayFrame(width: 1, height: 1, pixels: [0])
        DispatchQueue.concurrentPerform(iterations: 200) { i in
            clip.append(time: Double(i), frame: frame, anchors: nil, mouthOpen: 0)
            _ = clip.snapshot()
        }
        XCTAssertEqual(clip.count, 200)
    }
}
