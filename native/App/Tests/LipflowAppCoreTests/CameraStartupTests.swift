import XCTest
@testable import LipflowAppCore

final class CameraStartupTests: XCTestCase {
    func testZeroFramesRetriesOnceWithFreshDeadline() {
        var startup = CameraStartup(now: 10)
        XCTAssertEqual(startup.check(frames: 0, error: nil, now: 13.9), .wait)
        XCTAssertEqual(startup.check(frames: 0, error: nil, now: 14), .restart)
        XCTAssertEqual(startup.check(frames: 0, error: nil, now: 17.9), .wait)
        XCTAssertEqual(startup.check(frames: 0, error: nil, now: 18),
                       .failed("No frames after restarting. Check the camera and try again."))
    }

    func testFramesAfterRestartCompleteStartup() {
        var startup = CameraStartup(now: 0)
        XCTAssertEqual(startup.check(frames: 0, error: nil, now: 4), .restart)
        XCTAssertEqual(startup.check(frames: 1, error: nil, now: 8), .ready)
    }

    func testOpenErrorIsReportedImmediately() {
        var startup = CameraStartup(now: 0)
        XCTAssertEqual(startup.check(frames: 0, error: "No camera found", now: 1), .failed("No camera found"))
    }
}
