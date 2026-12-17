import Foundation
import LipflowAppCore

enum PrefKey {
    static let ptt = "pttKey"
    static let camera = "cameraID"
    static let cleanup = "cleanup"
    static let showLiveWords = "showLiveWords"
    static let showLipPreview = "showLipPreview"
    static let saveClips = "saveClips"
    static let onboarded = "onboarded"
    static let askedInputMonitoring = "askedInputMonitoring"
    static let askedAccessibility = "askedAccessibility"
    static let shareUsage = "shareUsage"
    static let usageNoticeShown = "usageNoticeShown"
    static let lastVersion = "lastVersion"
}

/// Settings in UserDefaults. SwiftUI views bind the same keys with @AppStorage; everything else
/// reads them here (UserDefaults is safe to read from any thread).
enum Prefs {
    private static var defaults: UserDefaults { .standard }

    static func registerDefaults() {
        defaults.register(defaults: [
            PrefKey.ptt: PTTKey.rightOption.rawValue,
            PrefKey.camera: "auto",
            PrefKey.cleanup: CleanupChoice.automatic.rawValue,
            PrefKey.showLiveWords: true,
            PrefKey.showLipPreview: true,
            PrefKey.saveClips: false,
            PrefKey.onboarded: false,
            PrefKey.askedInputMonitoring: false,
            PrefKey.askedAccessibility: false,
            PrefKey.shareUsage: true,
            PrefKey.usageNoticeShown: false,
        ])
    }

    static var pttKey: PTTKey {
        PTTKey(rawValue: defaults.string(forKey: PrefKey.ptt) ?? "") ?? .rightOption
    }

    /// "auto" (the Mac's own camera, never an iPhone) or an AVCaptureDevice uniqueID.
    static var cameraID: String { defaults.string(forKey: PrefKey.camera) ?? "auto" }

    static var cleanup: CleanupChoice {
        CleanupChoice(rawValue: defaults.string(forKey: PrefKey.cleanup) ?? "") ?? .automatic
    }

    static var showLiveWords: Bool { defaults.bool(forKey: PrefKey.showLiveWords) }
    static var saveClips: Bool { defaults.bool(forKey: PrefKey.saveClips) }

    static var onboarded: Bool {
        get { defaults.bool(forKey: PrefKey.onboarded) }
        set { defaults.set(newValue, forKey: PrefKey.onboarded) }
    }

    static var askedInputMonitoring: Bool {
        get { defaults.bool(forKey: PrefKey.askedInputMonitoring) }
        set { defaults.set(newValue, forKey: PrefKey.askedInputMonitoring) }
    }

    static var askedAccessibility: Bool {
        get { defaults.bool(forKey: PrefKey.askedAccessibility) }
        set { defaults.set(newValue, forKey: PrefKey.askedAccessibility) }
    }

    /// Share anonymous usage counts (Settings, and Turn off on the setup's last page).
    static var shareUsage: Bool { defaults.bool(forKey: PrefKey.shareUsage) }

    /// The setup's last page, which says what is counted, has been shown. Nothing is sent before.
    static var usageNoticeShown: Bool {
        get { defaults.bool(forKey: PrefKey.usageNoticeShown) }
        set { defaults.set(newValue, forKey: PrefKey.usageNoticeShown) }
    }

    /// The version that ran last, for `app.updated`.
    static var lastVersion: String? {
        get { defaults.string(forKey: PrefKey.lastVersion) }
        set { defaults.set(newValue, forKey: PrefKey.lastVersion) }
    }
}

/// Files under ~/Library/Application Support/Lipflow (LIPFLOW_HOME overrides, as in Python).
enum Storage {
    static let home: URL = {
        if let custom = ProcessInfo.processInfo.environment["LIPFLOW_HOME"], !custom.isEmpty {
            return URL(fileURLWithPath: custom, isDirectory: true)
        }
        let support = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask).first
            ?? URL(fileURLWithPath: NSHomeDirectory()).appendingPathComponent("Library/Application Support")
        return support.appendingPathComponent("Lipflow", isDirectory: true)
    }()

    static var history: URL { home.appendingPathComponent("history.jsonl") }
    static var words: URL { home.appendingPathComponent("words.txt") }
    static var clips: URL { home.appendingPathComponent("clips/dictations", isDirectory: true) }
    static let keepClips = 100

    static func ensureHome() {
        try? FileManager.default.createDirectory(at: home, withIntermediateDirectories: true)
    }

    /// Create an empty file if it doesn't exist (so "Open history" has something to open).
    static func touch(_ url: URL) {
        ensureHome()
        if !FileManager.default.fileExists(atPath: url.path) {
            FileManager.default.createFile(atPath: url.path, contents: Data())
        }
    }

    /// Your custom words, creating words.txt from the template the first time.
    static func loadWords() -> [String] {
        ensureHome()
        if !FileManager.default.fileExists(atPath: words.path) {
            try? Vocab.template.write(to: words, atomically: true, encoding: .utf8)
        }
        guard let contents = try? String(contentsOf: words, encoding: .utf8) else { return [] }
        return Vocab.parse(contents)
    }

    static func appendHistory(_ entry: HistoryEntry) {
        guard let line = entry.jsonLine() else { return }
        touch(history)
        do {
            let handle = try FileHandle(forWritingTo: history)
            defer { try? handle.close() }
            try handle.seekToEnd()
            try handle.write(contentsOf: Data((line + "\n").utf8))
        } catch {
            Log.app.error("history: \(error.localizedDescription, privacy: .public)")
        }
    }

    /// Keep the mouth crops of a recent dictation (local only, last 100), so accuracy changes can be
    /// measured on your real clips: `<ms>.npy` (T × 96 × 96 uint8) plus `<ms>.json`.
    static func keepClip(crops: [UInt8], frames: Int, candidates: [String], text: String) {
        let fm = FileManager.default
        do {
            try fm.createDirectory(at: clips, withIntermediateDirectories: true)
            let stem = String(Int(Date().timeIntervalSince1970 * 1000))
            try NPY.uint8(crops, shape: [frames, 96, 96]).write(to: clips.appendingPathComponent(stem + ".npy"))
            let meta = try JSONSerialization.data(withJSONObject: ["raw": candidates, "text": text], options: [.sortedKeys])
            try meta.write(to: clips.appendingPathComponent(stem + ".json"))
            let kept = try fm.contentsOfDirectory(atPath: clips.path).filter { $0.hasSuffix(".npy") }.sorted()
            for old in kept.dropLast(keepClips) {
                let oldStem = String(old.dropLast(4))
                try? fm.removeItem(at: clips.appendingPathComponent(oldStem + ".npy"))
                try? fm.removeItem(at: clips.appendingPathComponent(oldStem + ".json"))
            }
        } catch {
            Log.app.error("keep clip: \(error.localizedDescription, privacy: .public)")
        }
    }
}
