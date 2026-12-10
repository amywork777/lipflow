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

/// Colours. The brand pink is for the lips and a few small marks (the page icons, the live
/// meter), never for controls: buttons and switches use the system accent, as in any Mac app.
/// Status colours are the system ones, so they adapt to light and dark mode.
enum Palette {
    static let accent = Color(red: 0.93, green: 0.27, blue: 0.42)  // lip pink
    static let green = Color.green
    static let amber = Color.orange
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
