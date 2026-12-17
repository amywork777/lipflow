import AppKit
import LipflowAppCore
import SwiftUI

/// Lipflow: hold a key, silently mouth words at the webcam, let go, and the text is pasted at the
/// cursor. A menu-bar app (LSUIElement): no Dock icon, no main window.
@main
struct LipflowApp: App {
    @NSApplicationDelegateAdaptor(AppDelegate.self) private var appDelegate

    init() {
        Prefs.registerDefaults()
    }

    var body: some Scene {
        MenuBarExtra {
            MenuContent(controller: AppController.shared)
        } label: {
            MenuBarIcon(controller: AppController.shared)
        }
    }
}

@MainActor
final class AppDelegate: NSObject, NSApplicationDelegate {
    func applicationDidFinishLaunching(_ notification: Notification) {
        AppController.shared.start()
    }

    func applicationShouldHandleReopen(_ sender: NSApplication, hasVisibleWindows flag: Bool) -> Bool {
        AppController.shared.handleReopen()
        return false
    }

    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool {
        false
    }

    func applicationWillTerminate(_ notification: Notification) {
        AppController.shared.shutdown()
    }
}

private struct MenuBarIcon: View {
    @ObservedObject var controller: AppController

    var body: some View {
        Image(systemName: controller.isListening ? "mouth.fill" : "mouth")
    }
}

private struct MenuContent: View {
    @ObservedObject var controller: AppController
    @AppStorage(PrefKey.ptt) private var keyRaw = PTTKey.rightOption.rawValue
    @AppStorage(PrefKey.cleanup) private var cleanupRaw = CleanupChoice.automatic.rawValue
    @AppStorage(PrefKey.showLipPreview) private var showLipPreview = true
    @AppStorage(PrefKey.onboarded) private var onboarded = false

    private var key: PTTKey { PTTKey(rawValue: keyRaw) ?? .rightOption }
    private var cleanup: CleanupChoice { CleanupChoice(rawValue: cleanupRaw) ?? .automatic }

    var body: some View {
        Text(controller.statusLine)
        Text("Hold \(key.shortName) to dictate")
        if !onboarded {
            Button("Finish Setting Up…") { controller.showOnboarding(at: .welcome) }
        }
        Divider()
        Button("Copy Last Dictation") { controller.copyLast() }
            .disabled(controller.lastOutput.isEmpty)
        Button("Open History") { controller.openHistory() }
        Button("Edit Custom Words…") { controller.openWords() }
        Divider()
        Picker(selection: $cleanupRaw) {
            ForEach(CleanupChoice.allCases) { choice in
                Text(choice.title).tag(choice.rawValue)
            }
        } label: {
            Text("Cleanup: \(Cleaner.summary(for: cleanup))")
        }
        Toggle("Show Lip Preview", isOn: $showLipPreview)
        Divider()
        Button("About Lipflow") { controller.showAbout() }
        Button("Settings…") { controller.showSettings() }
            .keyboardShortcut(",", modifiers: .command)
        Divider()
        Button("Quit Lipflow") { controller.quit() }
            .keyboardShortcut("q", modifiers: .command)
    }
}
