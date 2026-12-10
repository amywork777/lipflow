import AppKit
import LipflowAppCore
import SwiftUI

/// First-run setup: Welcome → Permissions → Try it → Done. Port of `lipflow/onboarding.py`, minus
/// the practice-and-train steps (the native app ships ready to use).
enum OnboardingStep: Int, CaseIterable {
    case welcome, permissions, tryIt, done
}

@MainActor
final class OnboardingModel: ObservableObject {
    @Published private(set) var step: OnboardingStep = .welcome
    @Published private(set) var granted: [Permission: Bool] = [:]
    @Published var launchAtLogin = true
    weak var controller: AppController?
    private var timer: Timer?

    init(controller: AppController) {
        self.controller = controller
        refresh()
    }

    func go(to next: OnboardingStep) {
        step = next
        controller?.tryIt = next == .tryIt ? AppController.TryIt.waiting : nil
        if next == .done { launchAtLogin = LaunchAtLogin.isEnabled || !Prefs.onboarded }
    }

    /// Live permission status, every second while the window is open.
    func startPolling() {
        refresh()
        guard timer == nil else { return }
        timer = repeatingTimer(every: 1) { [weak self] _ in self?.refresh() }
    }

    func stopPolling() {
        timer?.invalidate()
        timer = nil
    }

    func refresh() {
        var now: [Permission: Bool] = [:]
        for permission in Permission.allCases { now[permission] = Permissions.isGranted(permission) }
        if now != granted { granted = now }
        // Input Monitoring just turned on: try the key again without waiting for the retry timer.
        if now[.inputMonitoring] == true, controller?.hotkeyReady == false {
            controller?.installHotkey()
        }
    }

    func isGranted(_ permission: Permission) -> Bool { granted[permission] ?? false }

    var allGranted: Bool { Permission.allCases.allSatisfy { isGranted($0) } }

    /// macOS can keep a denial for the life of the process: offer a restart once you've been sent
    /// to System Settings and the grant still hasn't arrived (or the key still can't be heard).
    var needsRestart: Bool {
        let inputStuck = Prefs.askedInputMonitoring
            && (!isGranted(.inputMonitoring) || controller?.hotkeyReady == false)
        let accessStuck = Prefs.askedAccessibility && !isGranted(.accessibility)
        return inputStuck || accessStuck
    }
}

@MainActor
final class OnboardingWindow {
    private let model: OnboardingModel
    private let window: AppWindow

    init(controller: AppController) {
        let model = OnboardingModel(controller: controller)
        self.model = model
        window = AppWindow(title: "Set up Lipflow", size: OnboardingView.size,
                           content: OnboardingView(model: model, controller: controller))
        window.onClose = { [weak controller, weak model] in
            model?.stopPolling()
            controller?.onboardingClosed()
        }
    }

    var isVisible: Bool { window.isVisible }

    func show(at step: OnboardingStep) {
        model.go(to: step)
        model.startPolling()
        window.show()
    }

    func close() {
        window.close()
    }
}

// MARK: - Views

struct OnboardingView: View {
    static let size = NSSize(width: 560, height: 540)

    @ObservedObject var model: OnboardingModel
    @ObservedObject var controller: AppController

    var body: some View {
        VStack(spacing: 0) {
            Group {
                switch model.step {
                case .welcome: WelcomePage(model: model)
                case .permissions: PermissionsPage(model: model)
                case .tryIt: TryItPage(model: model, controller: controller)
                case .done: DonePage(model: model, controller: controller)
                }
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .top)
            StepDots(current: model.step)
        }
        .padding(.horizontal, 44)
        .padding(.top, 40)
        .padding(.bottom, 20)
        .frame(width: Self.size.width, height: Self.size.height)
    }
}

private struct PageHeader: View {
    let symbol: String
    let title: String
    let subtitle: String
    var tint: Color = Palette.accent

    var body: some View {
        VStack(spacing: 12) {
            ZStack {
                Circle().fill(tint.opacity(0.18))
                Image(systemName: symbol)
                    .font(.system(size: 26, weight: .semibold))
                    .foregroundStyle(tint)
            }
            .frame(width: 64, height: 64)
            Text(title)
                .font(.system(size: 24, weight: .bold))
                .multilineTextAlignment(.center)
            Text(subtitle)
                .font(.system(size: 13.5))
                .foregroundStyle(.secondary)
                .multilineTextAlignment(.center)
                .fixedSize(horizontal: false, vertical: true)
        }
    }
}

private struct PrimaryButton: View {
    let title: String
    let action: () -> Void

    init(_ title: String, action: @escaping () -> Void) {
        self.title = title
        self.action = action
    }

    var body: some View {
        Button(action: action) {
            Text(title).frame(minWidth: 180)
        }
        .buttonStyle(.borderedProminent)
        .controlSize(.large)
        .tint(Palette.accent)
        .keyboardShortcut(.defaultAction)
    }
}

private struct StepDots: View {
    let current: OnboardingStep

    var body: some View {
        HStack(spacing: 8) {
            ForEach(OnboardingStep.allCases, id: \.rawValue) { step in
                Capsule()
                    .fill(step == current ? Palette.accent : Color.secondary.opacity(0.3))
                    .frame(width: step == current ? 18 : 7, height: 7)
            }
        }
        .animation(.easeInOut(duration: 0.2), value: current)
    }
}

private struct WelcomePage: View {
    @ObservedObject var model: OnboardingModel

    var body: some View {
        VStack(spacing: 24) {
            PageHeader(symbol: "mouth", title: "Lipflow reads your lips",
                       subtitle: "Hold a key, silently mouth what you want to type, let go, and the text "
                           + "appears wherever your cursor is. No sound, no microphone.")
            Label("The camera only runs while you hold the key, and the video never leaves your Mac.",
                  systemImage: "lock.fill")
                .font(.system(size: 12.5))
                .foregroundStyle(.secondary)
                .multilineTextAlignment(.center)
            Spacer()
            PrimaryButton("Get started") { model.go(to: .permissions) }
            Spacer().frame(height: 8)
        }
    }
}

private struct PermissionsPage: View {
    @ObservedObject var model: OnboardingModel

    var body: some View {
        VStack(spacing: 20) {
            PageHeader(symbol: "lock.shield", title: "Three permissions",
                       subtitle: "macOS asks for each one once. Allow it, then come back here.")
            VStack(spacing: 10) {
                ForEach(Permission.allCases, id: \.self) { permission in
                    PermissionRow(permission: permission, granted: model.isGranted(permission)) {
                        Permissions.request(permission)
                        model.refresh()
                    }
                }
            }
            Spacer()
            PrimaryButton(model.allGranted ? "Continue" : "Waiting for permissions…") { model.go(to: .tryIt) }
                .disabled(!model.allGranted)
            HStack(spacing: 16) {
                if model.needsRestart {
                    Button("Turned them on? Restart Lipflow") { Relaunch.now() }
                }
                if !model.allGranted {
                    Button("Skip for now") { model.go(to: .tryIt) }
                }
            }
            .buttonStyle(.link)
            .font(.system(size: 12))
            .frame(height: 18)
        }
    }
}

private struct PermissionRow: View {
    let permission: Permission
    let granted: Bool
    let allow: () -> Void

    var body: some View {
        HStack(spacing: 14) {
            Image(systemName: permission.symbol)
                .font(.system(size: 17))
                .frame(width: 28)
            VStack(alignment: .leading, spacing: 2) {
                Text(permission.title).font(.system(size: 14, weight: .semibold))
                Text(permission.reason).font(.system(size: 12)).foregroundStyle(.secondary)
            }
            Spacer()
            if granted {
                Image(systemName: "checkmark.circle.fill")
                    .font(.system(size: 20))
                    .foregroundStyle(Palette.green)
            } else {
                Button("Allow", action: allow)
            }
        }
        .padding(.horizontal, 14)
        .padding(.vertical, 10)
        .background(Color.primary.opacity(0.06), in: RoundedRectangle(cornerRadius: 12, style: .continuous))
    }
}

private struct TryItPage: View {
    @ObservedObject var model: OnboardingModel
    @ObservedObject var controller: AppController
    @AppStorage(PrefKey.ptt) private var keyRaw = PTTKey.rightOption.rawValue

    private var key: PTTKey { PTTKey(rawValue: keyRaw) ?? .rightOption }

    var body: some View {
        VStack(spacing: 20) {
            PageHeader(symbol: "quote.bubble", title: "Try it",
                       subtitle: "Hold \(key.shortName), silently mouth “hello world” facing the camera, then let go. "
                           + "Double-tap the key for hands-free; Esc cancels.")
            status
                .frame(maxWidth: .infinity, minHeight: 110)
                .padding(16)
                .background(Color.primary.opacity(0.06), in: RoundedRectangle(cornerRadius: 14, style: .continuous))
            if !controller.hotkeyReady {
                HStack(spacing: 10) {
                    Label("Lipflow can't hear the key yet.", systemImage: "exclamationmark.triangle.fill")
                        .foregroundStyle(Palette.amber)
                    Button("Restart Lipflow") { Relaunch.now() }
                }
                .font(.system(size: 12))
            }
            Spacer()
            HStack(spacing: 12) {
                Button("Back") { model.go(to: .permissions) }
                    .controlSize(.large)
                PrimaryButton(isSuccess ? "Continue" : "Skip") { model.go(to: .done) }
            }
        }
    }

    private var isSuccess: Bool {
        if case .result = controller.tryIt { return true }
        return false
    }

    @ViewBuilder
    private var status: some View {
        switch controller.modelState {
        case .failed(let message):
            Text(message).foregroundStyle(Palette.amber)
        case .loading:
            VStack(spacing: 10) {
                ProgressView()
                Text("Loading the lip-reading model…").foregroundStyle(.secondary)
            }
        case .ready:
            practiceStatus
        }
    }

    @ViewBuilder
    private var practiceStatus: some View {
        switch controller.tryIt ?? .waiting {
        case .waiting:
            Text("Waiting for you to hold \(key.shortName)…").foregroundStyle(.secondary)
        case .listening(let text):
            VStack(spacing: 6) {
                Label("Listening", systemImage: "mouth.fill").foregroundStyle(Palette.accent)
                Text(text.isEmpty ? " " : text).font(.system(size: 15)).foregroundStyle(.secondary)
            }
        case .reading(let text):
            VStack(spacing: 6) {
                Label("Reading your lips…", systemImage: "waveform")
                Text(text.isEmpty ? " " : text).font(.system(size: 15)).foregroundStyle(.secondary)
            }
        case .result(let text):
            VStack(spacing: 8) {
                Text("Lipflow read").font(.system(size: 12, weight: .semibold)).foregroundStyle(.secondary)
                Text("“\(text)”").font(.system(size: 20, weight: .semibold)).multilineTextAlignment(.center)
                Text("In any app, this is pasted at your cursor. Try again or continue.")
                    .font(.system(size: 12)).foregroundStyle(.secondary)
            }
        case .problem(let title, let advice):
            VStack(spacing: 6) {
                Label(title, systemImage: "exclamationmark.triangle.fill").foregroundStyle(Palette.amber)
                Text(advice).foregroundStyle(.secondary)
            }
        }
    }
}

private struct DonePage: View {
    @ObservedObject var model: OnboardingModel
    @ObservedObject var controller: AppController
    @AppStorage(PrefKey.ptt) private var keyRaw = PTTKey.rightOption.rawValue
    @AppStorage(PrefKey.shareUsage) private var shareUsage = true

    var body: some View {
        VStack(spacing: 22) {
            PageHeader(symbol: "checkmark", title: "You're all set",
                       subtitle: "Lipflow lives in the menu bar. Hold the key anywhere and mouth your words.",
                       tint: Palette.green)
            Form {
                Picker("Push-to-talk key", selection: $keyRaw) {
                    ForEach(PTTKey.allCases) { key in
                        Text(key.title).tag(key.rawValue)
                    }
                }
                Toggle("Open Lipflow when you log in", isOn: $model.launchAtLogin)
                if UsageReporter.available {
                    Toggle(isOn: $shareUsage) {
                        Text("Share anonymous usage counts")
                        Text(UsageNotice.short)
                    }
                }
            }
            .formStyle(.grouped)
            .scrollDisabled(true)
            .frame(height: UsageReporter.available ? 196 : 130)
            .onAppear { Prefs.usageNoticeShown = true }
            .onChange(of: shareUsage) {
                if !shareUsage { UsageReporter.shared.turnedOff() }
            }
            Spacer()
            PrimaryButton("Start using Lipflow") {
                controller.finishOnboarding(launchAtLogin: model.launchAtLogin)
            }
        }
    }
}
