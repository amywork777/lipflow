import AppKit
import CoreGraphics
import LipflowAppCore

/// kCGEventSourceUserData on every event Lipflow posts, so its own tap ignores them (as in Python).
let lipflowEventMark: Int64 = 0x11FF10
private let escapeKeyCode: Int64 = 53

/// The global push-to-talk key: a listen-only CGEvent tap on flagsChanged and keyDown.
/// Needs Input Monitoring (CGPreflightListenEventAccess / CGRequestListenEventAccess).
/// Port of `lipflow/hotkey.py`; the timing lives in PushToTalkState.
@MainActor
final class Hotkey {
    var onKeyDown: () -> Void = {}
    var onKeyUp: () -> Void = {}
    var onOtherKey: (_ isEscape: Bool) -> Void = { _ in }

    private(set) var isInstalled = false
    private var tap: CFMachPort?
    private var source: CFRunLoopSource?

    /// False until Input Monitoring is allowed (tapCreate returns nil without it).
    @discardableResult
    func install() -> Bool {
        if isInstalled { return true }
        let mask: CGEventMask = (1 << CGEventType.flagsChanged.rawValue) | (1 << CGEventType.keyDown.rawValue)
        guard let tap = CGEvent.tapCreate(tap: .cgSessionEventTap,
                                          place: .headInsertEventTap,
                                          options: .listenOnly,
                                          eventsOfInterest: mask,
                                          callback: hotkeyTapCallback,
                                          userInfo: Unmanaged.passUnretained(self).toOpaque()) else {
            return false
        }
        let source = CFMachPortCreateRunLoopSource(kCFAllocatorDefault, tap, 0)
        CFRunLoopAddSource(CFRunLoopGetMain(), source, .commonModes)
        CGEvent.tapEnable(tap: tap, enable: true)
        self.tap = tap
        self.source = source
        isInstalled = true
        Log.app.info("push-to-talk key installed")
        return true
    }

    fileprivate func handle(type: CGEventType, event: CGEvent) {
        if type == .tapDisabledByTimeout || type == .tapDisabledByUserInput {
            if let tap { CGEvent.tapEnable(tap: tap, enable: true) }
            return
        }
        if event.getIntegerValueField(.eventSourceUserData) == lipflowEventMark {
            return  // our own paste
        }
        let code = event.getIntegerValueField(.keyboardEventKeycode)
        if type == .keyDown {
            // Option+letter is a real shortcut (typing special characters), not dictation.
            onOtherKey(code == escapeKeyCode)
            return
        }
        guard type == .flagsChanged else { return }
        let key = Prefs.pttKey  // read per event, so a new choice in Settings applies at once
        guard code == key.keyCode else { return }
        if event.flags.rawValue & key.deviceMask != 0 {
            onKeyDown()
        } else {
            onKeyUp()
        }
    }
}

/// The tap's run-loop source is on the main run loop, so this runs on the main thread.
private func hotkeyTapCallback(proxy: CGEventTapProxy, type: CGEventType, event: CGEvent,
                               refcon: UnsafeMutableRawPointer?) -> Unmanaged<CGEvent>? {
    if let refcon {
        let hotkey = Unmanaged<Hotkey>.fromOpaque(refcon).takeUnretainedValue()
        MainActor.assumeIsolated {
            hotkey.handle(type: type, event: event)
        }
    }
    return Unmanaged.passUnretained(event)
}
