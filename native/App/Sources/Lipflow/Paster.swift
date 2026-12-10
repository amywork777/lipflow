import AppKit
import Carbon.HIToolbox
import CoreGraphics

/// Insert text at the cursor of whatever app is focused: clipboard + ⌘V, then put the clipboard
/// back. Port of `lipflow/paste.py`. Posting ⌘V needs Accessibility.
@MainActor
enum Paster {
    static var canPaste: Bool { AXIsProcessTrusted() }

    static func copy(_ text: String) {
        let pasteboard = NSPasteboard.general
        pasteboard.clearContents()
        pasteboard.setString(text, forType: .string)
    }

    static func paste(_ text: String, restoreAfter seconds: Double = 0.5) {
        guard !text.isEmpty else { return }
        let pasteboard = NSPasteboard.general
        let saved = snapshot(pasteboard)
        pasteboard.clearContents()
        pasteboard.setString(text, forType: .string)
        let change = pasteboard.changeCount
        pressCommandV()
        onMain(after: seconds) {
            // Don't clobber something you copied in the meantime.
            guard pasteboard.changeCount == change, let saved, !saved.isEmpty else { return }
            pasteboard.clearContents()
            pasteboard.writeObjects(saved)
        }
    }

    /// A copy of every item and type on the pasteboard (text, images, files…).
    private static func snapshot(_ pasteboard: NSPasteboard) -> [NSPasteboardItem]? {
        guard let items = pasteboard.pasteboardItems, !items.isEmpty else { return nil }
        return items.map { item in
            let copy = NSPasteboardItem()
            for type in item.types {
                if let data = item.data(forType: type) {
                    copy.setData(data, forType: type)
                }
            }
            return copy
        }
    }

    private static func pressCommandV() {
        let source = CGEventSource(stateID: .hidSystemState)
        let v = KeyLayout.keyCode(for: "v") ?? CGKeyCode(kVK_ANSI_V)
        guard let down = CGEvent(keyboardEventSource: source, virtualKey: v, keyDown: true),
              let up = CGEvent(keyboardEventSource: source, virtualKey: v, keyDown: false) else { return }
        for event in [down, up] {
            event.flags = .maskCommand  // never inherit the held push-to-talk modifier
            event.setIntegerValueField(.eventSourceUserData, value: lipflowEventMark)
        }
        down.post(tap: .cgAnnotatedSessionEventTap)
        onMain(after: 0.01) {
            up.post(tap: .cgAnnotatedSessionEventTap)
        }
    }
}

/// Which key types a given character in the current layout, so ⌘V is right on Dvorak, AZERTY…
/// (the Python app always sends the QWERTY V key, kVK_ANSI_V = 9).
@MainActor
enum KeyLayout {
    // VERIFY: Carbon Text Input Source / UCKeyTranslate signatures as imported into Swift.
    static func keyCode(for character: Character) -> CGKeyCode? {
        guard let target = character.utf16.first,
              let source = TISCopyCurrentASCIICapableKeyboardLayoutInputSource()?.takeRetainedValue(),
              let property = TISGetInputSourceProperty(source, kTISPropertyUnicodeKeyLayoutData) else { return nil }
        let layoutData = Unmanaged<CFData>.fromOpaque(property).takeUnretainedValue() as Data
        let keyboardType = UInt32(LMGetKbdType())
        return layoutData.withUnsafeBytes { (buffer: UnsafeRawBufferPointer) -> CGKeyCode? in
            guard let layout = buffer.baseAddress?.assumingMemoryBound(to: UCKeyboardLayout.self) else { return nil }
            let maxLength = 4
            for code in 0..<128 {
                var deadKeyState: UInt32 = 0
                var length = 0  // UniCharCount, which Swift imports as Int
                var chars = [UniChar](repeating: 0, count: maxLength)
                let status = UCKeyTranslate(layout, UInt16(code), UInt16(kUCKeyActionDisplay), 0, keyboardType,
                                            OptionBits(kUCKeyTranslateNoDeadKeysMask), &deadKeyState,
                                            maxLength, &length, &chars)
                if status == noErr, length == 1, chars[0] == target {
                    return CGKeyCode(code)
                }
            }
            return nil
        }
    }
}
