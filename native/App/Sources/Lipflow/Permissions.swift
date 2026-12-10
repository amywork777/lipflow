import AppKit
import ApplicationServices
import AVFoundation
import CoreGraphics
import ServiceManagement

/// The three things macOS asks you to allow.
enum Permission: CaseIterable, Hashable {
    case camera            // to see your mouth
    case inputMonitoring   // to notice the push-to-talk key (CGEvent tap)
    case accessibility     // to paste (posting ⌘V into the app you're using)

    var title: String {
        switch self {
        case .camera: return "Camera"
        case .inputMonitoring: return "Input Monitoring"
        case .accessibility: return "Accessibility"
        }
    }

    var reason: String {
        switch self {
        case .camera: return "to see your mouth while you hold the key"
        case .inputMonitoring: return "to notice the push-to-talk key"
        case .accessibility: return "to paste into the app you're using"
        }
    }

    var symbol: String {
        switch self {
        case .camera: return "camera.fill"
        case .inputMonitoring: return "keyboard"
        case .accessibility: return "text.cursor"
        }
    }

    /// The pane in System Settings → Privacy & Security.
    var settingsURL: URL {
        let anchor: String
        switch self {
        case .camera: anchor = "Privacy_Camera"
        case .inputMonitoring: anchor = "Privacy_ListenEvent"
        case .accessibility: anchor = "Privacy_Accessibility"
        }
        return URL(string: "x-apple.systempreferences:com.apple.preference.security?\(anchor)")!
    }
}

@MainActor
enum Permissions {
    static func isGranted(_ permission: Permission) -> Bool {
        switch permission {
        case .camera: return AVCaptureDevice.authorizationStatus(for: .video) == .authorized
        case .inputMonitoring: return CGPreflightListenEventAccess()
        case .accessibility: return AXIsProcessTrusted()
        }
    }

    static var allGranted: Bool { Permission.allCases.allSatisfy { isGranted($0) } }

    /// Each permission is asked for once with the system prompt; after that the button opens the
    /// right pane of System Settings (macOS shows its prompt only once per app).
    static func request(_ permission: Permission) {
        switch permission {
        case .camera:
            if AVCaptureDevice.authorizationStatus(for: .video) == .notDetermined {
                AVCaptureDevice.requestAccess(for: .video) { _ in }
            } else {
                openSettings(.camera)
            }
        case .inputMonitoring:
            if Prefs.askedInputMonitoring {
                openSettings(.inputMonitoring)
            } else {
                Prefs.askedInputMonitoring = true
                // The first call shows the system prompt, which has its own "Open System Settings".
                _ = CGRequestListenEventAccess()
            }
        case .accessibility:
            if Prefs.askedAccessibility {
                openSettings(.accessibility)
            } else {
                Prefs.askedAccessibility = true
                // kAXTrustedCheckOptionPrompt, spelled out: the global is not concurrency-safe in Swift 6.
                let options = ["AXTrustedCheckOptionPrompt": true] as CFDictionary
                _ = AXIsProcessTrustedWithOptions(options)
            }
        }
    }

    static func openSettings(_ permission: Permission) {
        NSWorkspace.shared.open(permission.settingsURL)
    }
}

@MainActor
enum LaunchAtLogin {
    static var isEnabled: Bool { SMAppService.mainApp.status == .enabled }

    static func set(_ enabled: Bool) {
        do {
            if enabled {
                if SMAppService.mainApp.status != .enabled { try SMAppService.mainApp.register() }
            } else if SMAppService.mainApp.status == .enabled {
                // VERIFY: resolves to the synchronous `unregister() throws`, not the async overload.
                try SMAppService.mainApp.unregister()
            }
        } catch {
            Log.app.error("launch at login: \(error.localizedDescription, privacy: .public)")
        }
    }
}

@MainActor
enum Relaunch {
    /// macOS can keep a denied Input Monitoring grant for the life of the process, so a switch
    /// turned on in System Settings may need a fresh launch to take effect.
    static func now() {
        let path = Bundle.main.bundlePath
        guard path.hasSuffix(".app") else {
            NSApp.terminate(nil)  // run from a build folder: nothing to reopen
            return
        }
        let reopen = Process()
        reopen.executableURL = URL(fileURLWithPath: "/bin/sh")
        reopen.arguments = ["-c", "sleep 0.8; /usr/bin/open \"$0\"", path]
        do {
            try reopen.run()
        } catch {
            Log.app.error("relaunch: \(error.localizedDescription, privacy: .public)")
        }
        NSApp.terminate(nil)
    }
}
