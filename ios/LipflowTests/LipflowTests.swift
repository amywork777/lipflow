import XCTest
import CoreML
@testable import Lipflow
final class LipflowTests: XCTestCase {
    func testROIParityWithPython() throws {
        let bundle = Bundle(for: Self.self)
        let raw = try Data(contentsOf: XCTUnwrap(bundle.url(forResource: "gray", withExtension: "bin")))
        let expected = try Data(contentsOf: XCTUnwrap(bundle.url(forResource: "expected", withExtension: "bin")))
        let meta = try JSONSerialization.jsonObject(with: Data(contentsOf: XCTUnwrap(bundle.url(forResource: "roi-fixture", withExtension: "json")))) as! [String:Any]
        let reference = try JSONDecoder().decode([Double].self, from: Data(contentsOf: XCTUnwrap(Bundle.main.url(forResource: "reference", withExtension: "json"))))
        let frames = (0..<9).map { raw.subdata(in: ($0*256*256)..<(($0+1)*256*256)) }
        let actual = try XCTUnwrap(ROI.crops(frames, width: 256, height: 256, anchors: meta["anchors"] as! [[NSNumber]], reference: reference.map { NSNumber(value: $0) }))
        XCTAssertEqual(actual.count, expected.count)
        let maxError = zip(actual,expected).map { abs(Int($0)-Int($1)) }.max()!
        XCTAssertLessThanOrEqual(maxError, 1)
    }
    func testBlankSeparatesRepeatedTokens() {
        XCTAssertEqual(LipDecode.text([0,1,1,0,1,2,2,3], tokens: ["<blank>","▁HI","▁AMY","<eos>"]), "HI HI AMY")
    }
    func testResamplingUsesNextFrame() {
        XCTAssertEqual(LipDecode.indices([0,0.033,0.067,0.1]), [0,2,3])
        XCTAssertEqual(LipDecode.indices([]), [])
    }
    func testNormalizationAndCenterCrop() throws {
        var data = Data(repeating: 0, count: 10*96*96)
        data[4*96+4] = 255
        let tensor = try LipDecode.tensor(data,count:10)
        XCTAssertEqual(tensor[0].floatValue,(1-0.421)/0.165,accuracy:0.0001)
        XCTAssertEqual(tensor[1].floatValue,-0.421/0.165,accuracy:0.0001)
        XCTAssertThrowsError(try LipDecode.tensor(data,count:9))
    }
    func testSampleModelInference() async throws {
        let bundle = Bundle(for: Flow.self)
        let data = try Data(contentsOf: XCTUnwrap(bundle.url(forResource:"sample",withExtension:"roi")))
        let metadata = try JSONSerialization.jsonObject(with: Data(contentsOf: XCTUnwrap(bundle.url(forResource:"sample",withExtension:"json")))) as! [String:Any]
        let store = ModelStore()
        let result = try await store.infer(crops:data,count:metadata["frames"] as! Int)
        XCTAssertEqual(result,metadata["text"] as! String)
        // Exercise both bounds of the converted dynamic time dimension.
        _ = try await store.infer(crops: Data(repeating: 128, count: 10*96*96), count: 10)
        _ = try await store.infer(crops: Data(repeating: 128, count: 250*96*96), count: 250)
    }
}
