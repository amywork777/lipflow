import Foundation

/// A startup gets four seconds per attempt and one fresh capture session on timeout.
public struct CameraStartup {
    public enum Action: Equatable {
        case wait, restart, failed(String), ready
    }

    private var attemptStarted: TimeInterval
    private var didRetry = false

    public init(now: TimeInterval) {
        attemptStarted = now
    }

    public mutating func check(frames: Int, error: String?, now: TimeInterval) -> Action {
        if frames > 0 { return .ready }
        if let error { return .failed(error) }
        guard now - attemptStarted >= 4 else { return .wait }
        guard !didRetry else {
            return .failed("No frames after restarting. Check the camera and try again.")
        }
        didRetry = true
        attemptStarted = now
        return .restart
    }
}
