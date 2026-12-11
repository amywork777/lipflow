import AppKit
import AVFoundation
import LipflowAppCore

/// Wires the key, the camera, the model and the HUD together. Port of the `Lipflow` class in
/// `lipflow/app.py`: start / stop / cancel, the 0.45 s preview loop, the final read after a
/// 0.4 s tail, paste, history.
@MainActor
final class AppController: ObservableObject {
    static let shared = AppController()

    enum ModelState: Equatable {
        case loading
        case ready
        case failed(String)
    }

    /// The onboarding "Try it" step: what happened to the last practice dictation.
    enum TryIt: Equatable {
        case waiting
        case listening(String)
        case reading(String)
        case result(String)
        case problem(String, String)
    }

    @Published private(set) var modelState: ModelState = .loading
    @Published private(set) var isListening = false
    @Published private(set) var lastOutput = ""
    @Published private(set) var hotkeyReady = false
    /// Non-nil while the onboarding "Try it" step is showing: results go there instead of pasting.
    @Published var tryIt: TryIt?

    let hud = HUD()
    let camera = Camera()
    private let clock = SessionClock()
    private lazy var dictation = Dictation(clock: clock)
    private let hotkey = Hotkey()
    private lazy var ptt = PushToTalkState(
        onStart: { [weak self] handsFree in MainActor.assumeIsolated { self?.startDictation(handsFree: handsFree) } },
        onStop: { [weak self] in MainActor.assumeIsolated { self?.stopDictation() } },
        onCancel: { [weak self] silent in MainActor.assumeIsolated { self?.cancelDictation(silent: silent) } })

    private var started = false
    private var handsFree = false
    private var pendingStop: Int?
    private var releasedAt: Double?  // when the key was let go, for the log
    private var pacer = PreviewPacer()
    private var previewTimer: Timer?
    private var hotkeyRetry: Timer?
    private var lastPasteAt: Date?
    private var onboarding: OnboardingWindow?
    private var settings: AppWindow?

    private init() {}

    var statusLine: String {
        switch modelState {
        case .loading: return "Lipflow is loading…"
        case .ready: return "Lipflow is ready"
        case .failed: return "Lipflow can't load its model"
        }
    }

    // MARK: launch

    func start() {
        guard !started else { return }
        started = true
        NSApp.setActivationPolicy(.accessory)  // LSUIElement does this in the bundle; also for `swift run`
        Prefs.registerDefaults()
        Storage.ensureHome()
        _ = Storage.loadWords()
        camera.delegate = self
        #if DEBUG
        if let folder = UISnapshots.folder {
            UISnapshots.run(self, into: folder)
            return
        }
        #endif

        hotkey.onKeyDown = { [weak self] in self?.ptt.keyDown(at: ProcessInfo.processInfo.systemUptime) }
        hotkey.onKeyUp = { [weak self] in self?.ptt.keyUp(at: ProcessInfo.processInfo.systemUptime) }
        hotkey.onOtherKey = { [weak self] isEscape in self?.ptt.otherKey(isEsc: isEscape) }
        installHotkey()

        loadModel()
        UsageReporter.shared.launched()
        if !Prefs.onboarded {
            showOnboarding(at: .welcome)
        } else if !Permissions.allGranted {
            showOnboarding(at: .permissions)
        } else {
            hud.show(.reading, "Lipflow", "Loading the lip-reading model…")
        }
    }

    func shutdown() {
        camera.close()
        UsageReporter.shared.flushBeforeQuit()
    }

    /// How the dictation in progress was started, for usage counts ("hold" or "handsfree").
    private var trigger = "hold"

    /// Counts a dictation event unless it is the setup's practice run.
    private func count(_ event: String, _ properties: [String: Usage.Value] = [:], practice: Bool? = nil) {
        guard !(practice ?? (tryIt != nil)) else { return }
        var props = properties
        props["trigger"] = .word(trigger)
        UsageReporter.shared.record(event, props)
    }

    /// The tap can only be created once Input Monitoring is allowed. Don't trigger the system
    /// prompt before onboarding has explained it; after that, keep trying every 2 s so a grant
    /// takes effect without a restart whenever macOS allows it.
    func installHotkey() {
        if mayAskForInputMonitoring, hotkey.install() {
            hotkeyReady = true
            hotkeyRetry?.invalidate()
            hotkeyRetry = nil
            return
        }
        guard hotkeyRetry == nil else { return }
        hotkeyRetry = repeatingTimer(every: 2) { [weak self] timer in
            guard let self else {
                timer.invalidate()
                return
            }
            if self.mayAskForInputMonitoring, self.hotkey.install() {
                self.hotkeyReady = true
                timer.invalidate()
                self.hotkeyRetry = nil
            }
        }
    }

    private var mayAskForInputMonitoring: Bool {
        Prefs.onboarded || Prefs.askedInputMonitoring || CGPreflightListenEventAccess()
    }

    private func loadModel() {
        modelState = .loading
        dictation.load { [weak self] result in
            guard let self else { return }
            switch result {
            case .success:
                self.modelState = .ready
                if Prefs.onboarded, self.onboarding?.isVisible != true {
                    self.hud.show(.done, "Lipflow is ready", "Hold \(Prefs.pttKey.shortName) and mouth your words",
                                  hideAfter: 2.5)
                }
            case .failure(let error):
                UsageReporter.shared.record("app.error", ["where": .word("models"), "code": .word("load_failed")])
                self.modelState = .failed(describe(error))
                self.hud.show(.error, "Couldn't load the model", String(describe(error).prefix(90)),
                              hideAfter: 6)
            }
        }
    }

    // MARK: push-to-talk (main thread)

    private func startDictation(handsFree requestedHandsFree: Bool) {
        switch modelState {
        case .loading:
            hud.show(.error, "Still loading", "The model is almost ready…", hideAfter: 1.5)
            return
        case .failed:
            hud.show(.error, "Model unavailable", "Reinstall Lipflow from the latest DMG", hideAfter: 3)
            return
        case .ready:
            break
        }
        if let token = pendingStop {  // pressed again during the tail: finish the last one now
            finishStop(token)
        }
        if requestedHandsFree, camera.recording != nil {
            // the second tap of a double-tap: keep the recording going
            handsFree = true
            hud.show(.listening, "Hands-free · tap to finish", hud.text)
            trigger = "handsfree"
            return
        }
        switch AVCaptureDevice.authorizationStatus(for: .video) {
        case .authorized:
            break
        case .notDetermined:
            AVCaptureDevice.requestAccess(for: .video) { _ in }
            hud.show(.error, "Allow the camera", "Then hold the key again", hideAfter: 3)
            return
        default:
            hud.show(.error, "No camera access", "Allow Lipflow in System Settings → Privacy → Camera", hideAfter: 5)
            return
        }
        let session = clock.bump()
        handsFree = requestedHandsFree
        trigger = requestedHandsFree ? "handsfree" : "hold"
        count("dictation.started")
        let recording = camera.startRecording()
        Cleaner.prepareForNextClean()
        isListening = true
        hud.show(.listening, requestedHandsFree ? "Hands-free · tap to finish" : "Listening",
                 camera.isReady ? "" : HUDMetrics.startingCamera)
        if tryIt != nil { tryIt = .listening("") }
        startPreviews(session: session, recording: recording)
    }

    private func stopDictation() {
        handsFree = false
        guard let recording = camera.recording else { return }
        let token = clock.bump()
        pendingStop = token
        releasedAt = ProcessInfo.processInfo.systemUptime
        isListening = false
        pacer.release()  // no preview may start during the tail: the final read comes next
        hud.show(.reading, "Reading your lips", recording.frameCount > 0 ? hud.text : "")
        if tryIt != nil { tryIt = .reading(hud.text) }
        // Keep filming a moment: the last word needs the frames after it.
        onMain(after: ClipCheck.tailSeconds) { [weak self] in self?.finishStop(token) }
    }

    private func finishStop(_ token: Int) {
        guard pendingStop == token else { return }
        pendingStop = nil
        guard let recording = camera.stopRecording() else { return }
        let practice = tryIt != nil
        dictation.finish(recording: recording, tryIt: practice,
                         progress: { [weak self] raw in self?.hud.setText(raw) },
                         { [weak self] outcome in self?.finished(outcome, practice: practice) })
    }

    private func cancelDictation(silent: Bool, countAs reason: String? = nil) {
        pendingStop = nil
        isListening = false
        pacer.release()
        clock.bump()
        handsFree = false
        if camera.stopRecording() != nil {
            if let reason {
                count("dictation.failed", ["reason": .word(reason)])
            } else {
                count("dictation.cancelled")
            }
        }
        if silent {
            hud.hide()
        } else {
            hud.show(.error, "Cancelled", "", hideAfter: 0.8)
        }
        if tryIt != nil { tryIt = .waiting }
    }

    // MARK: previews

    /// How often the preview timer checks the camera startup and whether a preview is due.
    static let previewTick = 0.05

    /// While you hold the key: greedy reads of the clip so far into the HUD, every 0.45 s, or
    /// less often when the model is slow (PreviewPacer: at least twice the last preview's model
    /// time apart), so the final read rarely waits behind one. One preview at a time, none after
    /// release; stale ones are dropped by the session clock.
    private func startPreviews(session: Int, recording: Recording) {
        previewTimer?.invalidate()
        pacer = PreviewPacer()
        var startup = CameraStartup(now: ProcessInfo.processInfo.systemUptime)
        previewTimer = repeatingTimer(every: AppController.previewTick) { [weak self] timer in
            guard let self, self.clock.current == session else {
                timer.invalidate()
                return
            }
            let frames = recording.frameCount
            let now = ProcessInfo.processInfo.systemUptime
            switch startup.check(frames: frames, error: self.camera.error, now: now) {
            case .wait:
                return
            case .restart:
                self.camera.restartIfStalled(recording)
                self.hud.setText(HUDMetrics.restartingCamera)
                return
            case .failed(let message):
                timer.invalidate()
                self.ptt.reset()
                self.cancelDictation(silent: true, countAs: "camera")
                Log.camera.error("camera problem: \(message, privacy: .public)")
                UsageReporter.shared.record("app.error", ["where": .word("camera"), "code": .word("no_frames")])
                self.hud.show(.error, "Camera problem", message, hideAfter: 5)
                if self.tryIt != nil { self.tryIt = .problem("Camera problem", message) }
                return
            case .ready:
                break
            }
            guard Prefs.showLiveWords || self.tryIt != nil, frames >= ClipCheck.previewMinFrames,
                  self.pacer.begin(at: now) else { return }
            self.dictation.preview(session: session, recording: recording) { [weak self] text, cost in
                // A newer dictation has its own pacer: leave it alone.
                guard let self, self.clock.current == session else { return }
                self.pacer.finished(cost: cost)
                guard let text else { return }
                self.hud.setText(text)
                if self.tryIt != nil { self.tryIt = .listening(text) }
            }
        }
    }

    // MARK: results

    private func finished(_ outcome: DictationOutcome, practice: Bool) {
        if let releasedAt, case .success = outcome {
            let seconds = ProcessInfo.processInfo.systemUptime - releasedAt
            Log.model.info("text ready \(seconds, format: .fixed(precision: 2), privacy: .public) s after letting go of the key")
        }
        releasedAt = nil
        switch outcome {
        case .problem(let title, let advice):
            count("dictation.failed", ["reason": .word(Usage.reason(forProblem: title))], practice: practice)
            hud.show(.error, title, advice, hideAfter: 2.2)
            if tryIt != nil { tryIt = .problem(title, advice) }
        case .success(let result):
            if practice {
                if tryIt != nil { tryIt = .result(result.text) }
                hud.show(.done, "Lipflow read", result.text, hideAfter: 2.4)
                return
            }
            var output = result.text
            if let last = lastPasteAt, Date().timeIntervalSince(last) < ClipCheck.joinWindow {
                output = " " + output
            }
            lastOutput = result.text
            lastPasteAt = Date()
            count("dictation.completed", [
                "durationMs": .int(Int(result.duration * 1000)),
                "latencyMs": .int(Int(result.latency * 1000)),
                "frames": .int(result.frames),
                "words": .int(Usage.wordCount(result.text)),
                "cleanup": .word(Usage.cleanupKind(result.cleanup)),
                "output": .word(Paster.canPaste ? "pasted" : "copied"),
            ], practice: false)
            if Paster.canPaste {
                Paster.paste(output)
                hud.show(.done, "Pasted", result.text, hideAfter: 2.4)
            } else {
                Paster.copy(result.text)
                hud.show(.done, "Copied · allow Accessibility to paste", result.text, hideAfter: 3.5)
            }
            dictation.remember(result)
        }
    }

    // MARK: menu actions

    func copyLast() {
        guard !lastOutput.isEmpty else { return }
        Paster.copy(lastOutput)
    }

    func openHistory() {
        Storage.touch(Storage.history)
        TextFiles.open(Storage.history)
    }

    func openWords() {
        _ = Storage.loadWords()
        TextFiles.open(Storage.words)
    }

    func openDataFolder() {
        Storage.ensureHome()
        NSWorkspace.shared.open(Storage.home)
    }

    func quit() {
        camera.close()
        NSApp.terminate(nil)
    }

    /// Opening Lipflow.app while it runs brings up Settings (or setup, first time): the menu-bar
    /// icon can be hidden behind the notch when the menu bar is full.
    func handleReopen() {
        if Prefs.onboarded {
            showSettings()
        } else {
            showOnboarding(at: .welcome)
        }
    }

    // MARK: windows

    func showSettings() {
        if settings == nil {
            settings = AppWindow(title: "Lipflow Settings", size: SettingsView.size, showsTitle: true,
                                 content: SettingsView(controller: self))
        }
        settings?.show()
    }

    /// The standard About panel, with a line on what Lipflow is and a link to the project.
    func showAbout() {
        let paragraph = NSMutableParagraphStyle()
        paragraph.alignment = .center
        let small: [NSAttributedString.Key: Any] = [
            .font: NSFont.systemFont(ofSize: NSFont.smallSystemFontSize),
            .foregroundColor: NSColor.secondaryLabelColor,
            .paragraphStyle: paragraph,
        ]
        let credits = NSMutableAttributedString(string: "Silent dictation from your lips.\nRuns on this Mac.\n\n",
                                                attributes: small)
        var link = small
        link[.link] = URL(string: "https://github.com/amywork777/lipflow")
        credits.append(NSAttributedString(string: "github.com/amywork777/lipflow", attributes: link))
        credits.append(NSAttributedString(string: "\n\n" + ModelLicense.notice + " ", attributes: small))
        var license = small
        license[.link] = ModelLicense.url
        credits.append(NSAttributedString(string: "License", attributes: license))
        NSApp.activate()
        NSApp.orderFrontStandardAboutPanel(options: [.credits: credits])
    }

    #if DEBUG
    func snapshotState(model: ModelState, hotkeyReady ready: Bool) {
        modelState = model
        hotkeyReady = ready
    }

    func closeOnboardingForSnapshots() {
        onboarding?.close()
    }
    #endif

    func showOnboarding(at step: OnboardingStep) {
        if onboarding == nil {
            onboarding = OnboardingWindow(controller: self)
        }
        hud.hide()  // drop the "Loading…" pill
        onboarding?.show(at: step)
    }

    func onboardingClosed() {
        tryIt = nil
    }

    func finishOnboarding(launchAtLogin: Bool) {
        Prefs.onboarded = true
        LaunchAtLogin.set(launchAtLogin)
        tryIt = nil
        onboarding?.close()
        installHotkey()
        hud.show(.done, "Lipflow is ready", "Hold \(Prefs.pttKey.shortName) anywhere and mouth your words", hideAfter: 3)
    }

    func resetOnboarding() {
        Prefs.onboarded = false
        settings?.close()
        showOnboarding(at: .welcome)
    }
}

extension AppController: CameraDelegate {
    func camera(_ camera: Camera, didProduce frame: MouthFrame) {
        if hud.text == HUDMetrics.startingCamera || hud.text == HUDMetrics.restartingCamera { hud.setText("") }
        hud.setFrame(frame)
    }

    func cameraRecordingTooLong(_ camera: Camera) {
        ptt.reset()
        stopDictation()
    }
}
