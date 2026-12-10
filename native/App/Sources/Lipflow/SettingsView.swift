import AppKit
import LipflowAppCore
import SwiftUI

/// Settings: push-to-talk key, camera, cleanup (+ Claude key), launch at login, live words, kept
/// clips, run setup again. Port of `lipflow/settings_window.py` without the training section.
struct SettingsView: View {
    static let size = NSSize(width: 520, height: 600)

    @ObservedObject var controller: AppController
    @AppStorage(PrefKey.ptt) private var keyRaw = PTTKey.rightOption.rawValue
    @AppStorage(PrefKey.camera) private var cameraID = "auto"
    @AppStorage(PrefKey.cleanup) private var cleanupRaw = CleanupChoice.automatic.rawValue
    @AppStorage(PrefKey.showLiveWords) private var showLiveWords = true
    @AppStorage(PrefKey.saveClips) private var saveClips = false
    @AppStorage(PrefKey.shareUsage) private var shareUsage = true
    @State private var launchAtLogin = false
    @State private var cameras: [CameraInfo] = []
    @State private var keyField = ""
    @State private var hasClaudeKey = false
    @State private var keyMessage = ""

    private var cleanup: CleanupChoice { CleanupChoice(rawValue: cleanupRaw) ?? .automatic }

    var body: some View {
        Form {
            Section("Dictation") {
                Picker("Push-to-talk key", selection: $keyRaw) {
                    ForEach(PTTKey.allCases) { key in
                        Text(key.title).tag(key.rawValue)
                    }
                }
                Picker("Camera", selection: $cameraID) {
                    Text("Automatic (built-in camera)").tag("auto")
                    ForEach(cameras) { camera in
                        Text(camera.name).tag(camera.id)
                    }
                }
                Toggle("Show live words while dictating", isOn: $showLiveWords)
            }

            Section {
                Picker("Cleanup", selection: $cleanupRaw) {
                    ForEach(CleanupChoice.allCases) { choice in
                        Text(choice.title).tag(choice.rawValue)
                    }
                }
                LabeledContent("In use", value: Cleaner.summary(for: cleanup))
                if hasClaudeKey {
                    HStack {
                        Label("Claude API key saved in your Keychain", systemImage: "key.fill")
                        Spacer()
                        Button("Remove") {
                            ClaudeKey.remove()
                            hasClaudeKey = false
                            keyMessage = ""
                        }
                    }
                } else {
                    HStack {
                        SecureField("Claude API key (optional)", text: $keyField)
                            .textFieldStyle(.roundedBorder)
                            .onSubmit(saveKey)
                        Button("Save", action: saveKey)
                            .disabled(keyField.trimmingCharacters(in: .whitespaces).isEmpty)
                    }
                }
                if !keyMessage.isEmpty {
                    Text(keyMessage).font(.caption).foregroundStyle(Palette.amber)
                }
            } header: {
                Text("Text cleanup")
            } footer: {
                Text("Apple Intelligence runs on this Mac. With Claude, only the lip reader's guesses (text, never "
                     + "video) are sent to Anthropic. Off uses offline rules.")
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }

            Section("General") {
                Toggle("Open Lipflow when you log in", isOn: $launchAtLogin)
                Toggle("Keep my last 100 clips on this Mac (to measure accuracy)", isOn: $saveClips)
                HStack {
                    Button("Edit custom words…") { controller.openWords() }
                    Button("Open data folder") { controller.openDataFolder() }
                    Spacer()
                    Button("Run setup again") { controller.resetOnboarding() }
                }
            }
            if UsageReporter.available {
                Section {
                    Toggle("Share usage data", isOn: $shareUsage)
                } footer: {
                    Text(UsageNotice.long)
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
            }
        }
        .formStyle(.grouped)
        .frame(width: Self.size.width, height: Self.size.height)
        .onChange(of: shareUsage) {
            if !shareUsage { UsageReporter.shared.turnedOff() }
        }
        .onAppear {
            if UsageReporter.available { Prefs.usageNoticeShown = true }
            cameras = Camera.list()
            launchAtLogin = LaunchAtLogin.isEnabled
            hasClaudeKey = ClaudeKey.isSet
        }
        .onChange(of: cameraID) {
            controller.camera.sourceChanged()
        }
        .onChange(of: launchAtLogin) {
            if launchAtLogin != LaunchAtLogin.isEnabled {
                LaunchAtLogin.set(launchAtLogin)
                launchAtLogin = LaunchAtLogin.isEnabled
            }
        }
    }

    private func saveKey() {
        let key = keyField.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !key.isEmpty else { return }
        if !key.hasPrefix("sk-ant-") {
            keyMessage = "That doesn't look like an Anthropic API key (they start with sk-ant-)."
            return
        }
        if ClaudeKey.save(key) {
            keyField = ""
            keyMessage = ""
            hasClaudeKey = true
        } else {
            keyMessage = "Couldn't save the key to your Keychain."
        }
    }
}
