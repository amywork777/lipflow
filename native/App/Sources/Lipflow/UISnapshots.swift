#if DEBUG
import AppKit
import LipflowAppCore
import SwiftUI

/// Debug builds only: `LIPFLOW_UI_SNAPSHOTS=<folder>` opens every screen (setup pages, Settings,
/// About, the HUD states, the menu-bar menu) in light and dark mode, saves a picture of each
/// window (`screencapture -l`, that window only) and quits. Run it from a copy of the app with its
/// own bundle id (native/scripts/ui-snapshots.sh) so it never touches your real settings.
@MainActor
enum UISnapshots {
    static var folder: URL? {
        guard let path = ProcessInfo.processInfo.environment["LIPFLOW_UI_SNAPSHOTS"], !path.isEmpty else { return nil }
        return URL(fileURLWithPath: path, isDirectory: true)
    }

    static func run(_ controller: AppController, into folder: URL) {
        try? FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        Task { @MainActor in
            for (name, appearance) in [("light", NSAppearance.Name.aqua), ("dark", .darkAqua)] {
                NSApp.appearance = NSAppearance(named: appearance)
                await pages(controller, folder, name)
            }
            NSApp.appearance = nil
            await hud(controller, folder)
            await menu(folder)
            NSApp.terminate(nil)
        }
    }

    private static func pages(_ controller: AppController, _ folder: URL, _ look: String) async {
        controller.snapshotState(model: .ready, hotkeyReady: true)
        let steps: [(String, OnboardingStep, AppController.TryIt?)] = [
            ("1-welcome", .welcome, nil),
            ("2-permissions", .permissions, nil),
            ("3-try-it", .tryIt, .waiting),
            ("4-try-it-result", .tryIt, .result("hello world")),
            ("5-done", .done, nil),
        ]
        for (name, step, tryIt) in steps {
            controller.showOnboarding(at: step)
            if let tryIt { controller.tryIt = tryIt }
            await capture(window(titled: "Set up Lipflow"), folder, "setup-\(name)-\(look)")
        }
        controller.closeOnboardingForSnapshots()
        controller.showSettings()
        await capture(window(titled: "Lipflow Settings"), folder, "settings-\(look)")
        window(titled: "Lipflow Settings")?.close()
        controller.showAbout()
        await capture(aboutWindow(), folder, "about-\(look)")
        aboutWindow()?.close()
    }

    private static func hud(_ controller: AppController, _ folder: URL) async {
        let states: [(String, HUDMode, String, String)] = [
            ("listening", .listening, "Listening", "hello wor"),
            ("reading", .reading, "Reading your lips", "hello world"),
            ("done", .done, "Pasted", "Hello world."),
            ("error", .error, "No lip movement", "Mouth the words clearly, no sound needed"),
        ]
        for (name, mode, title, text) in states {
            controller.hud.show(mode, title, text)
            if mode == .listening {
                for _ in 0..<12 { controller.hud.setFrame(fakeFrame()) }
            }
            await capture(NSApp.windows.first { $0 is HUDPanel }, folder, "hud-\(name)")
        }
        controller.hud.hide()
    }

    /// Opens the menu-bar menu, captures it from another thread (the menu blocks the main one) and
    /// closes it with Escape.
    private static func menu(_ folder: URL) async {
        guard let button = statusButton() else { return }
        let path = folder.appendingPathComponent("menu.png").path
        let pid = getpid()
        DispatchQueue.global().asyncAfter(deadline: .now() + 1.0) {
            let list = CGWindowListCopyWindowInfo([.optionOnScreenOnly], kCGNullWindowID) as? [[String: Any]] ?? []
            let menu = list.first {
                ($0[kCGWindowOwnerPID as String] as? Int32) == pid
                    && ($0[kCGWindowLayer as String] as? Int ?? 0) >= Int(CGWindowLevelForKey(.popUpMenuWindow))
            }
            if let id = menu?[kCGWindowNumber as String] as? Int {
                screencapture(id, path)
            }
            for down in [true, false] {
                CGEvent(keyboardEventSource: nil, virtualKey: 53, keyDown: down)?.postToPid(pid)
            }
        }
        button.performClick(nil)
        try? await Task.sleep(for: .milliseconds(300))
    }

    // MARK: helpers

    private static func capture(_ window: NSWindow?, _ folder: URL, _ name: String) async {
        try? await Task.sleep(for: .milliseconds(700))  // layout, animations, material
        guard let window else { return }
        let id = window.windowNumber
        let path = folder.appendingPathComponent(name + ".png").path
        await Task.detached { screencapture(id, path) }.value
    }

    nonisolated private static func screencapture(_ id: Int, _ path: String) {
        let process = Process()
        process.executableURL = URL(fileURLWithPath: "/usr/sbin/screencapture")
        process.arguments = ["-x", "-o", "-l", String(id), path]
        try? process.run()
        process.waitUntilExit()
    }

    private static func window(titled title: String) -> NSWindow? {
        NSApp.windows.first { $0.title == title && $0.isVisible }
    }

    private static func aboutWindow() -> NSWindow? {
        NSApp.windows.first { $0.isVisible && $0.className.contains("About") }
            ?? NSApp.windows.first { $0.isVisible && $0.title.isEmpty && $0.styleMask.contains(.titled) && !($0 is HUDPanel) }
    }

    private static func statusButton() -> NSStatusBarButton? {
        func find(_ view: NSView) -> NSStatusBarButton? {
            if let button = view as? NSStatusBarButton { return button }
            for sub in view.subviews { if let found = find(sub) { return found } }
            return nil
        }
        for window in NSApp.windows where window.className.contains("StatusBar") {
            if let view = window.contentView, let button = find(view) { return button }
        }
        return nil
    }

    /// A grey stand-in for the camera's mouth close-up, with an oval lip contour.
    private static func fakeFrame() -> MouthFrame {
        let w = MouthThumbnail.width, h = MouthThumbnail.height
        let space = CGColorSpaceCreateDeviceGray()
        let ctx = CGContext(data: nil, width: w, height: h, bitsPerComponent: 8, bytesPerRow: w,
                            space: space, bitmapInfo: CGImageAlphaInfo.none.rawValue)
        let gradient = CGGradient(colorsSpace: space,
                                  colors: [CGColor(gray: 0.62, alpha: 1), CGColor(gray: 0.32, alpha: 1)] as CFArray,
                                  locations: [0, 1])
        if let gradient {
            ctx?.drawRadialGradient(gradient, startCenter: CGPoint(x: w / 2, y: h / 2), startRadius: 0,
                                    endCenter: CGPoint(x: w / 2, y: h / 2), endRadius: CGFloat(w) * 0.7, options: [])
        }
        let lips = (0..<24).map { i -> CGPoint in
            let a = Double(i) / 24 * 2 * .pi
            return CGPoint(x: Double(w) / 2 + cos(a) * Double(w) * 0.28, y: Double(h) / 2 + sin(a) * Double(h) * 0.16)
        }
        return MouthFrame(image: ctx?.makeImage(), lips: lips, hasFace: true, level: Double.random(in: 0.2...0.9))
    }
}
#endif
