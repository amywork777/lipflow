import AppKit
import LipflowAppCore
import os
import SwiftUI
import UniformTypeIdentifiers

enum Log {
    static let app = Logger(subsystem: "com.lipflow.app", category: "app")
    static let camera = Logger(subsystem: "com.lipflow.app", category: "camera")
    static let model = Logger(subsystem: "com.lipflow.app", category: "model")
    static let cleanup = Logger(subsystem: "com.lipflow.app", category: "cleanup")
}

struct AppError: LocalizedError {
    let message: String
    var errorDescription: String? { message }
}

/// A readable message for any error (LipflowKit's errors are CustomStringConvertible, not
/// LocalizedError, so `localizedDescription` alone would say "error 0").
func describe(_ error: Error) -> String {
    if let localized = error as? LocalizedError, let text = localized.errorDescription { return text }
    return String(describing: error)
}

/// Run UI work on the main thread from the camera or model queue.
func onMain(_ work: @escaping @MainActor () -> Void) {
    DispatchQueue.main.async {
        MainActor.assumeIsolated { work() }
    }
}

func onMain(after seconds: Double, _ work: @escaping @MainActor () -> Void) {
    DispatchQueue.main.asyncAfter(deadline: .now() + seconds) {
        MainActor.assumeIsolated { work() }
    }
}

/// A repeating main-thread timer that keeps firing while a menu is open.
@MainActor
func repeatingTimer(every seconds: Double, _ tick: @escaping @MainActor (Timer) -> Void) -> Timer {
    let timer = Timer(timeInterval: seconds, repeats: true) { timer in
        MainActor.assumeIsolated { tick(timer) }
    }
    RunLoop.main.add(timer, forMode: .common)
    return timer
}

/// Run async work (Apple's model, URLSession) from the model queue and wait for it, at most
/// `timeout` seconds. The model queue is a plain serial DispatchQueue, not the Swift concurrency
/// pool, so blocking it here cannot starve the task it waits for.
func waitFor<T: Sendable>(timeout: Double, _ operation: @escaping @Sendable () async -> T?) -> T? {
    let done = DispatchSemaphore(value: 0)
    let result = Locked<T?>(nil)
    Task.detached(priority: .userInitiated) {
        result.set(await operation())
        done.signal()
    }
    guard done.wait(timeout: .now() + timeout) == .success else { return nil }
    return result.get()
}

/// Colours. Lipflow pink is the app's tint: the main buttons, switches and links, the page icons
/// and the live meter. Each shade is picked for contrast (WCAG): white button text on the fill is
/// 4.7:1 (light) and 4.5:1 (dark), pink text on the window 4.7:1 (light) and 5.6:1 (dark), and
/// the button against the window at least 3:1. Status colours are the system ones.
/// The bundled lip-reading model's terms, shown in onboarding, About and the README.
enum ModelLicense {
    static let notice = "Lip-reading model by Auto-AVSR, licensed for non-commercial research use only."
    static let url = URL(string: "https://github.com/amywork777/lipflow/blob/main/THIRD_PARTY_NOTICES")!
    /// One line for setup, with a "License" link.
    static var short: AttributedString {
        let line = "Model licensed for non-commercial research use only."
        return (try? AttributedString(markdown: "\(line) [License](\(url.absoluteString))")) ?? AttributedString(line)
    }
}

enum Palette {
    static let accent = dynamic(light: (0.78, 0.13, 0.32), dark: (1.00, 0.47, 0.60))
    static let buttonFill = dynamic(light: (0.84, 0.19, 0.36), dark: (0.85, 0.21, 0.38))
    static let buttonPressed = dynamic(light: (0.74, 0.14, 0.31), dark: (0.76, 0.16, 0.33))
    static let green = Color.green
    static let amber = Color.orange

    private static func dynamic(light: (CGFloat, CGFloat, CGFloat), dark: (CGFloat, CGFloat, CGFloat)) -> Color {
        Color(nsColor: NSColor(name: nil) { appearance in
            let c = appearance.bestMatch(from: [.aqua, .darkAqua]) == .darkAqua ? dark : light
            return NSColor(srgbRed: c.0, green: c.1, blue: c.2, alpha: 1)
        })
    }
}

/// Flat buttons for setup: a plain fill with no gloss or gradient, the main one in Lipflow pink
/// with white text, the other in a neutral fill. 32 pt tall, like a large system button.
struct FlatButtonStyle: ButtonStyle {
    var prominent = true
    @Environment(\.isEnabled) private var isEnabled

    func makeBody(configuration: Configuration) -> some View {
        let shape = RoundedRectangle(cornerRadius: 8, style: .continuous)
        return configuration.label
            .font(.body.weight(.medium))
            .foregroundStyle(foreground)
            .padding(.horizontal, Space.s)
            .frame(minHeight: 32)
            .background(fill(pressed: configuration.isPressed), in: shape)
            .contentShape(shape)
    }

    private var foreground: AnyShapeStyle {
        if !isEnabled { return AnyShapeStyle(.tertiary) }
        return prominent ? AnyShapeStyle(Color.white) : AnyShapeStyle(.primary)
    }

    private func fill(pressed: Bool) -> AnyShapeStyle {
        if !isEnabled { return AnyShapeStyle(.quinary) }
        if prominent { return AnyShapeStyle(pressed ? Palette.buttonPressed : Palette.buttonFill) }
        return AnyShapeStyle(Color.primary.opacity(pressed ? 0.14 : 0.08))
    }
}

/// The spacing system: an 8 pt grid (4 pt for the tightest pairs).
enum Space {
    static let xxs: CGFloat = 4
    static let xs: CGFloat = 8
    static let s: CGFloat = 16
    static let m: CGFloat = 24
    static let l: CGFloat = 32
    static let xl: CGFloat = 40
    static let xxl: CGFloat = 48
}

/// A regular window hosting a SwiftUI view (onboarding, settings). A menu-bar app has no main
/// window, so these are created on demand and brought to the front explicitly.
@MainActor
final class AppWindow: NSObject, NSWindowDelegate {
    let window: NSWindow
    var onClose: (() -> Void)?

    /// `showsTitle`: a regular title bar (Settings). Without it the content runs under a transparent
    /// title bar (setup).
    init<Content: View>(title: String, size: NSSize, showsTitle: Bool = false, content: Content) {
        window = NSWindow(contentRect: NSRect(origin: .zero, size: size),
                          styleMask: showsTitle ? [.titled, .closable, .miniaturizable]
                              : [.titled, .closable, .fullSizeContentView],
                          backing: .buffered, defer: false)
        super.init()
        window.contentViewController = NSHostingController(rootView: content)
        window.title = title
        if !showsTitle {
            window.titlebarAppearsTransparent = true
            window.titleVisibility = .hidden
            window.isMovableByWindowBackground = true
        }
        window.isReleasedWhenClosed = false
        window.setContentSize(size)
        window.delegate = self
    }

    var isVisible: Bool { window.isVisible }

    func show() {
        if !window.isVisible { window.center() }
        NSApp.activate()
        window.makeKeyAndOrderFront(nil)
        window.orderFrontRegardless()
    }

    func close() {
        window.close()  // runs windowWillClose, like the close button
    }

    func windowWillClose(_ notification: Notification) {
        onClose?()
    }
}

/// Open a text file in the user's plain-text editor (`open -t`): .jsonl has no default app.
@MainActor
enum TextFiles {
    static func open(_ url: URL) {
        let workspace = NSWorkspace.shared
        if let editor = workspace.urlForApplication(toOpen: .plainText) {
            workspace.open([url], withApplicationAt: editor, configuration: NSWorkspace.OpenConfiguration(),
                           completionHandler: nil)
        } else {
            workspace.open(url)
        }
    }
}
