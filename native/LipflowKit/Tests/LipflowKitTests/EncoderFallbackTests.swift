#if canImport(CoreML)
import CoreML
import XCTest
@testable import LipflowKit

final class EncoderFallbackTests: XCTestCase {
    private enum Failure: Error { case accelerator, cpu }

    func testDefaultAllowsNeuralEngineWithoutGPU() throws {
        var attempts: [MLComputeUnits] = []
        let result = try CoreMLModels.withCPUFallback(from: CoreMLModels.defaultEncoderUnits) { units in
            attempts.append(units)
            return 42
        }
        XCTAssertEqual(result, 42)
        XCTAssertEqual(attempts, [.cpuAndNeuralEngine])
    }

    func testAcceleratorErrorRetriesOnCPU() throws {
        var attempts: [MLComputeUnits] = []
        let result = try CoreMLModels.withCPUFallback(from: .cpuAndNeuralEngine) { units in
            attempts.append(units)
            guard units == .cpuOnly else { throw Failure.accelerator }
            return 42
        }
        XCTAssertEqual(result, 42)
        XCTAssertEqual(attempts, [.cpuAndNeuralEngine, .cpuOnly])
    }

    func testCPUErrorPropagatesWithoutRetry() {
        var attempts: [MLComputeUnits] = []
        XCTAssertThrowsError(try CoreMLModels.withCPUFallback(from: .cpuOnly) { units in
            attempts.append(units)
            throw Failure.cpu
        }) { error in
            XCTAssertEqual(error as? Failure, .cpu)
        }
        XCTAssertEqual(attempts, [.cpuOnly])
    }
}
#endif
