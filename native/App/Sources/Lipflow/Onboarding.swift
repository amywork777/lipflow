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

/// One layout for every page: the page's content centred in the space above a fixed footer, so
/// nothing jumps between pages; the footer holds the buttons, then the page dots well below them.
struct OnboardingView: View {
    static let size = NSSize(width: 520, height: 600)
    static let contentWidth: CGFloat = 432

    @ObservedObject var model: OnboardingModel
    @ObservedObject var controller: AppController

    var body: some View {
        VStack(spacing: 0) {
            Spacer(minLength: Space.xl)
            Group {
                switch model.step {
                case .welcome: WelcomePage(model: model)
                case .permissions: PermissionsPage(model: model)
                case .tryIt: TryItPage(model: model, controller: controller)
                case .done: DonePage(model: model, controller: controller)
                }
            }
            .frame(width: Self.contentWidth)
            Spacer(minLength: Space.l)
            Footer(model: model, controller: controller)
        }
        .padding(.bottom, Space.m)
        .frame(width: Self.size.width, height: Self.size.height)
        .tint(Palette.accent)
    }
}

/// The buttons for the current page, then the page dots, at the same place on every page.
private struct Footer: View {
    @ObservedObject var model: OnboardingModel
    @ObservedObject var controller: AppController

    var body: some View {
        VStack(spacing: Space.m) {
            VStack(spacing: Space.s) {
                HStack(spacing: Space.s) { buttons }
                    .frame(height: 32)
                secondary
                    .buttonStyle(.plain)
                    .foregroundStyle(Palette.accent)
                    .font(.callout)
                    .frame(height: 16)
            }
            StepDots(current: model.step)
        }
    }

    @ViewBuilder
    private var buttons: some View {
        switch model.step {
        case .welcome:
            PrimaryButton("Get Started") { model.go(to: .permissions) }
        case .permissions:
            PrimaryButton(model.allGranted ? "Continue" : "Waiting for Permissions…") { model.go(to: .tryIt) }
                .disabled(!model.allGranted)
        case .tryIt:
            SecondaryButton("Back") { model.go(to: .permissions) }
            PrimaryButton(tryItSucceeded ? "Continue" : "Skip") { model.go(to: .done) }
        case .done:
            PrimaryButton("Start Using Lipflow") {
                controller.finishOnboarding(launchAtLogin: model.launchAtLogin)
            }
        }
    }

    @ViewBuilder
    private var secondary: some View {
        switch model.step {
        case .permissions:
            HStack(spacing: Space.s) {
                if model.needsRestart {
                    Button("Turned them on? Restart Lipflow") { Relaunch.now() }
                }
                if !model.allGranted {
                    Button("Skip for now") { model.go(to: .tryIt) }
                }
            }
        default:
            Color.clear
        }
    }

    private var tryItSucceeded: Bool {
        if case .result = controller.tryIt { return true }
        return false
    }
}

private struct PageHeader: View {
    let symbol: String
    let title: String
    let subtitle: String
    var tint: Color = Palette.accent

    var body: some View {
        VStack(spacing: Space.s) {
            Image(systemName: symbol)
                .font(.system(size: 24, weight: .medium))
                .symbolRenderingMode(.hierarchical)
                .foregroundStyle(tint)
                .frame(width: 56, height: 56)
                .background(tint.opacity(0.12), in: Circle())
            VStack(spacing: Space.xs) {
                Text(title)
                    .font(.title.weight(.semibold))
                Text(subtitle)
                    .font(.body)
                    .foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
            }
            .multilineTextAlignment(.center)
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
            Text(title).frame(minWidth: 128)
        }
        .buttonStyle(FlatButtonStyle())
        .keyboardShortcut(.defaultAction)
    }
}

private struct SecondaryButton: View {
    let title: String
    let action: () -> Void

    init(_ title: String, action: @escaping () -> Void) {
        self.title = title
        self.action = action
    }

    var body: some View {
        Button(action: action) {
            Text(title).frame(minWidth: 80)
        }
        .buttonStyle(FlatButtonStyle(prominent: false))
    }
}

/// A page indicator like the system's: small dots, the current one in the primary colour.
private struct StepDots: View {
    let current: OnboardingStep

    var body: some View {
        HStack(spacing: Space.xs) {
            ForEach(OnboardingStep.allCases, id: \.rawValue) { step in
                Circle()
                    .fill(step == current ? AnyShapeStyle(.primary) : AnyShapeStyle(.quaternary))
                    .frame(width: 6, height: 6)
            }
        }
        .animation(.easeInOut(duration: 0.2), value: current)
        .accessibilityElement()
        .accessibilityLabel("Step \(current.rawValue + 1) of \(OnboardingStep.allCases.count)")
    }
}

/// A rounded group of rows, as in a grouped Form (Settings), for the setup pages.
private struct RowGroup<Content: View>: View {
    @ViewBuilder let content: Content

    var body: some View {
        VStack(spacing: 0) { content }
            .background(.quinary, in: RoundedRectangle(cornerRadius: 10, style: .continuous))
            .overlay(RoundedRectangle(cornerRadius: 10, style: .continuous).strokeBorder(.quaternary, lineWidth: 0.5))
    }
}

private struct WelcomePage: View {
    @ObservedObject var model: OnboardingModel

    var body: some View {
        VStack(spacing: Space.l) {
            PageHeader(symbol: "mouth", title: "Lipflow Reads Your Lips",
                       subtitle: "Hold a key, silently mouth what you want to type, let go, and the text "
                           + "appears wherever your cursor is. No sound, no microphone.")
            RowGroup {
                HStack(alignment: .firstTextBaseline, spacing: Space.s - Space.xxs) {
                    Image(systemName: "lock.fill").foregroundStyle(.secondary)
                    Text("The camera only runs while you hold the key, and video never leaves your Mac.")
                        .font(.callout)
                        .foregroundStyle(.secondary)
                        .fixedSize(horizontal: false, vertical: true)
                    Spacer(minLength: 0)
                }
                .padding(Space.s)
            }
            Text(ModelLicense.markdown)
                .font(.caption)
                .foregroundStyle(.secondary)
                .tint(Palette.accent)
                .multilineTextAlignment(.center)
                .fixedSize(horizontal: false, vertical: true)
        }
    }
}

private struct PermissionsPage: View {
    @ObservedObject var model: OnboardingModel

    var body: some View {
        VStack(spacing: Space.l) {
            PageHeader(symbol: "lock.shield", title: "Three Permissions",
                       subtitle: "macOS asks for each one once. Allow it, then come back here.")
            RowGroup {
                ForEach(Array(Permission.allCases.enumerated()), id: \.element) { index, permission in
                    if index > 0 { Divider().padding(.leading, 56) }
                    PermissionRow(permission: permission, granted: model.isGranted(permission)) {
                        Permissions.request(permission)
                        model.refresh()
                    }
                }
            }
        }
    }
}

private struct PermissionRow: View {
    let permission: Permission
    let granted: Bool
    let allow: () -> Void

    var body: some View {
        HStack(spacing: Space.s) {
            Image(systemName: permission.symbol)
                .font(.system(size: 16))
                .foregroundStyle(.secondary)
                .frame(width: 24)
            VStack(alignment: .leading, spacing: 2) {
                Text(permission.title).font(.headline)
                Text(permission.reason).font(.callout).foregroundStyle(.secondary)
            }
            Spacer(minLength: Space.xs)
            if granted {
                Label("Allowed", systemImage: "checkmark.circle.fill")
                    .labelStyle(.iconOnly)
                    .font(.system(size: 18))
                    .foregroundStyle(Palette.green)
                    .frame(minWidth: 64, alignment: .trailing)
            } else {
                Button("Allow", action: allow)
                    .frame(minWidth: 64, alignment: .trailing)
            }
        }
        .padding(.horizontal, Space.s)
        .frame(height: 56)
    }
}

private struct TryItPage: View {
    @ObservedObject var model: OnboardingModel
    @ObservedObject var controller: AppController
    @AppStorage(PrefKey.ptt) private var keyRaw = PTTKey.rightOption.rawValue

    private var key: PTTKey { PTTKey(rawValue: keyRaw) ?? .rightOption }

    var body: some View {
        VStack(spacing: Space.l) {
            PageHeader(symbol: "quote.bubble", title: "Try It",
                       subtitle: "Hold \(key.shortName), silently mouth “hello world” facing the camera, then "
                           + "let go. Double-tap the key for hands-free. Esc cancels.")
            VStack(spacing: Space.s) {
                RowGroup {
                    status
                        .frame(maxWidth: .infinity)
                        .frame(height: 112)
                        .padding(.horizontal, Space.s)
                }
                if !controller.hotkeyReady {
                    HStack(spacing: Space.xs) {
                        Label("Lipflow can't hear the key yet.", systemImage: "exclamationmark.triangle.fill")
                            .foregroundStyle(Palette.amber)
                        Button("Restart Lipflow") { Relaunch.now() }
                            .buttonStyle(.plain)
                            .foregroundStyle(Palette.accent)
                    }
                    .font(.callout)
                }
            }
        }
    }

    @ViewBuilder
    private var status: some View {
        switch controller.modelState {
        case .failed(let message):
            Label(message, systemImage: "exclamationmark.triangle.fill").foregroundStyle(Palette.amber)
        case .loading:
            VStack(spacing: Space.xs) {
                ProgressView().controlSize(.small)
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
            VStack(spacing: Space.xs) {
                KeyCap(key.shortName)
                Text("Waiting for you to hold the key…").foregroundStyle(.secondary)
            }
        case .listening(let text):
            VStack(spacing: Space.xs) {
                Label("Listening", systemImage: "mouth.fill").foregroundStyle(Palette.accent)
                Text(text.isEmpty ? " " : text).font(.title3).foregroundStyle(.secondary)
            }
        case .reading(let text):
            VStack(spacing: Space.xs) {
                Label("Reading your lips…", systemImage: "waveform").foregroundStyle(.secondary)
                Text(text.isEmpty ? " " : text).font(.title3).foregroundStyle(.secondary)
            }
        case .result(let text):
            VStack(spacing: Space.xs) {
                Text("Lipflow read").font(.callout).foregroundStyle(.secondary)
                Text("“\(text)”").font(.title2.weight(.semibold)).multilineTextAlignment(.center)
                Text("In any app, this is pasted at your cursor.").font(.callout).foregroundStyle(.secondary)
            }
        case .problem(let title, let advice):
            VStack(spacing: Space.xs) {
                Label(title, systemImage: "exclamationmark.triangle.fill").foregroundStyle(Palette.amber)
                Text(advice).font(.callout).foregroundStyle(.secondary).multilineTextAlignment(.center)
            }
        }
    }
}

/// A key drawn like a keyboard key, for "hold this key".
private struct KeyCap: View {
    let label: String
    init(_ label: String) { self.label = label }

    var body: some View {
        Text(label)
            .font(.system(.body, design: .rounded).weight(.medium))
            .padding(.horizontal, Space.s - Space.xxs)
            .frame(minWidth: 40, minHeight: 32)
            .background(.background, in: RoundedRectangle(cornerRadius: 6, style: .continuous))
            .overlay(RoundedRectangle(cornerRadius: 6, style: .continuous).strokeBorder(.tertiary, lineWidth: 0.5))
            .shadow(color: .black.opacity(0.15), radius: 0, y: 1)
    }
}

private struct DonePage: View {
    @ObservedObject var model: OnboardingModel
    @ObservedObject var controller: AppController
    @AppStorage(PrefKey.ptt) private var keyRaw = PTTKey.rightOption.rawValue
    @AppStorage(PrefKey.shareUsage) private var shareUsage = true

    var body: some View {
        VStack(spacing: Space.l) {
            PageHeader(symbol: "checkmark", title: "You're All Set",
                       subtitle: "Lipflow lives in the menu bar. Hold the key anywhere and mouth your words.",
                       tint: Palette.green)
            RowGroup {
                row("Push-to-talk key") {
                    Picker("Push-to-talk key", selection: $keyRaw) {
                        ForEach(PTTKey.allCases) { key in
                            Text(key.title).tag(key.rawValue)
                        }
                    }
                    .labelsHidden()
                    .fixedSize()
                }
                Divider().padding(.leading, Space.s)
                row("Open Lipflow when you log in") {
                    Toggle("Open Lipflow when you log in", isOn: $model.launchAtLogin).labelsHidden()
                }
                if UsageReporter.available {
                    Divider().padding(.leading, Space.s)
                    row("Share anonymous usage counts", note: UsageNotice.short) {
                        Toggle("Share anonymous usage counts", isOn: $shareUsage).labelsHidden()
                    }
                }
            }
            .toggleStyle(.switch)
            .onAppear { Prefs.usageNoticeShown = true }
            .onChange(of: shareUsage) {
                if !shareUsage { UsageReporter.shared.turnedOff() }
            }
        }
    }

    /// A row as in a grouped Form: the label on the left, the control on the right.
    private func row<Control: View>(_ label: String, note: String? = nil,
                                    @ViewBuilder _ control: () -> Control) -> some View {
        HStack(spacing: Space.s) {
            VStack(alignment: .leading, spacing: 2) {
                Text(label)
                if let note {
                    Text(note).font(.callout).foregroundStyle(.secondary)
                        .fixedSize(horizontal: false, vertical: true)
                }
            }
            Spacer(minLength: 0)
            control()
        }
        .padding(.horizontal, Space.s)
            .padding(.vertical, Space.xs + Space.xxs)
            .frame(minHeight: 44)
    }
}
