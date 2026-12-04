import Foundation

/// The push-to-talk key. Raw values match the Python app's names (`lipflow/hotkey.py`).
public enum PTTKey: String, CaseIterable, Identifiable, Sendable {
    case rightOption = "right_option"
    case leftOption = "left_option"
    case rightCommand = "right_command"
    case rightControl = "right_control"
    case fn = "fn"

    public var id: String { rawValue }

    /// Virtual key code (kVK_*) as reported in kCGKeyboardEventKeycode.
    public var keyCode: Int64 {
        switch self {
        case .rightOption: return 61
        case .leftOption: return 58
        case .rightCommand: return 54
        case .rightControl: return 62
        case .fn: return 63
        }
    }

    /// Device-specific modifier bit in CGEventFlags (NX_DEVICE*KEYMASK), set while this key is down.
    public var deviceMask: UInt64 {
        switch self {
        case .rightOption: return 0x0000_0040
        case .leftOption: return 0x0000_0020
        case .rightCommand: return 0x0000_0010
        case .rightControl: return 0x0000_2000
        case .fn: return 0x0080_0000
        }
    }

    /// For pickers: "Right Option (⌥)".
    public var title: String {
        switch self {
        case .rightOption: return "Right Option (⌥)"
        case .leftOption: return "Left Option (⌥)"
        case .rightCommand: return "Right Command (⌘)"
        case .rightControl: return "Right Control (⌃)"
        case .fn: return "Fn (🌐)"
        }
    }

    /// For sentences: "Hold Right ⌥ to dictate".
    public var shortName: String {
        switch self {
        case .rightOption: return "Right ⌥"
        case .leftOption: return "Left ⌥"
        case .rightCommand: return "Right ⌘"
        case .rightControl: return "Right ⌃"
        case .fn: return "Fn"
        }
    }
}

/// Push-to-talk timing, ported from `lipflow/ptt.py`.
///
/// Hold the key to dictate, release to type. Double-tap it to start hands-free mode; tap again to
/// stop. Esc cancels the current recording. Any other key pressed while the push-to-talk key is
/// held makes it a shortcut (Option+letter, Ctrl+C…), so that cancels too.
///
/// Not thread-safe: call it from one thread (the main thread, where the event tap delivers).
public final class PushToTalkState {
    /// Seconds between the two taps of a double-tap.
    public static let doubleTap: Double = 0.35
    /// A press shorter than this is a tap, not a hold.
    public static let tapMax: Double = 0.25

    private let onStart: (_ handsFree: Bool) -> Void
    private let onStop: () -> Void
    private let onCancel: (_ silent: Bool) -> Void

    public private(set) var isDown = false
    public private(set) var isActive = false
    public private(set) var isHandsFree = false
    private var downAt: Double = 0
    private var lastTap: Double = -.infinity

    public init(onStart: @escaping (_ handsFree: Bool) -> Void,
                onStop: @escaping () -> Void,
                onCancel: @escaping (_ silent: Bool) -> Void) {
        self.onStart = onStart
        self.onStop = onStop
        self.onCancel = onCancel
    }

    /// A key other than the push-to-talk key went down.
    public func otherKey(isEsc: Bool) {
        if isEsc && isActive {
            isActive = false
            isHandsFree = false
            onCancel(false)
        } else if isDown && !isHandsFree {
            isDown = false
            if isActive {
                isActive = false
                onCancel(false)
            }
        }
    }

    /// `now`: a monotonic clock in seconds (ProcessInfo.systemUptime).
    public func keyDown(at now: Double) {
        if isDown { return }  // key repeat
        isDown = true
        downAt = now
        if isHandsFree { return }  // stop happens on release
        if !isActive {
            isActive = true
            onStart(false)
        }
    }

    public func keyUp(at now: Double) {
        guard isDown else { return }
        isDown = false
        let held = now - downAt
        if isHandsFree {
            isHandsFree = false
            isActive = false
            onStop()
        } else if held < Self.tapMax {
            if now - lastTap < Self.doubleTap {
                isHandsFree = true  // second tap: keep listening until the next tap
                lastTap = -.infinity
                onStart(true)
            } else {
                lastTap = now
                isActive = false
                onCancel(true)
            }
        } else if isActive {
            isActive = false
            onStop()
        }
    }

    /// Forget the current press (used when a recording is stopped for another reason, such as the
    /// 60 s limit), so the next press starts cleanly.
    public func reset() {
        isDown = false
        isActive = false
        isHandsFree = false
    }
}
