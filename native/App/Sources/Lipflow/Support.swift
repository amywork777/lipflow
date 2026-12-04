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

enum Palette {
    static let accent = Color(red: 1.0, green: 0.33, blue: 0.45)  // lip pink
    static let green = Color(red: 0.30, green: 0.85, blue: 0.55)
    static let amber = Color(red: 1.0, green: 0.72, blue: 0.25)
}

/// A regular window hosting a SwiftUI view (onboarding, settings). A menu-bar app has no main
/// window, so these are created on demand and brought to the front explicitly.
@MainActor
final class AppWindow: NSObject, NSWindowDelegate {
    let window: NSWindow
    var onClose: (() -> Void)?

    init<Content: View>(title: String, size: NSSize, content: Content) {
        window = NSWindow(contentRect: NSRect(origin: .zero, size: size),
                          styleMask: [.titled, .closable, .fullSizeContentView],
                          backing: .buffered, defer: false)
        super.init()
        window.contentViewController = NSHostingController(rootView: content)
        window.title = title
        window.titlebarAppearsTransparent = true
        window.titleVisibility = .hidden
        window.isMovableByWindowBackground = true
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
