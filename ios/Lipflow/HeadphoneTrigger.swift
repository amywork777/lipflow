import Foundation
import CoreMotion

/// Experimental foreground trigger. Call all methods on main queue.
/// Caller must add NSMotionUsageDescription, obtain camera permission, and call
/// stop() on backgrounding. onCapture(false) must finish/cancel capture.
final class HeadphoneTrigger {
    private let manager = CMHeadphoneMotionManager()
    var onCapture: ((Bool) -> Void)?
    var onRate: ((Double) -> Void)?
    private var last = 0.0, activeSince = 0.0, quietSince = 0.0
    private var recording = false
    private var baseline = 0.0
    private var calibrationEnd = 0.0
    func start() -> Bool {
        stop()
        guard manager.isDeviceMotionAvailable else { return false }
        manager.startDeviceMotionUpdates(to: .main) { [weak self] motion, error in
            guard let self else { return }
            guard error == nil, let motion else { self.stop(); return }
            self.consume(motion)
        }
        return true
    }
    func stop() {
        manager.stopDeviceMotionUpdates()
        if recording { onCapture?(false) }
        recording = false; last = 0; activeSince = 0; quietSince = 0
        baseline = 0; calibrationEnd = 0
    }
    private func consume(_ m: CMDeviceMotion) {
        let t = m.timestamp
        if last > 0 {
            let dt = t-last
            guard dt > 0, dt < 0.5 else { stop(); return }
            onRate?(1/dt)
        }
        last = t
        let a = m.userAcceleration
        let energy = sqrt(a.x*a.x+a.y*a.y+a.z*a.z)
        if calibrationEnd == 0 { calibrationEnd = t+2 }
        if t < calibrationEnd { baseline = baseline*0.9+energy*0.1; return }
        // Untuned hypothesis: motion above resting floor; NOT a speech classifier.
        let moving = energy > max(0.015, baseline*3)
        if moving { quietSince = 0; if activeSince == 0 { activeSince = t } }
        else { if quietSince == 0 { quietSince = t }; if !recording { activeSince = 0 } }
        if !recording && moving && t-activeSince >= 0.2 {
            recording = true; activeSince = t; onCapture?(true)
        }
        if recording && ((quietSince > 0 && t-quietSince >= 0.8) || t-activeSince >= 10) {
            recording = false; activeSince = 0; onCapture?(false)
        }
    }
}
