import Foundation
import LipflowAppCore

/// Sends `Usage` events to Lipflow's receiver, as Studio's `StudioAnalytics.ts` does: buffered,
/// sent in batches of up to 20 about once a second, a failed batch tried again with backoff up to
/// five times, and on Share usage data turned off, a deletion of everything sent under the install
/// id that it keeps asking for until the receiver takes it. All state lives on one serial queue.
final class UsageReporter: @unchecked Sendable {
    static let shared = UsageReporter()

    /// Set by build-app.sh from LIPFLOW_USAGE_URL. A build without it (any local build) sends nothing.
    static let receiver: String? = {
        let value = Bundle.main.object(forInfoDictionaryKey: "LipflowUsageURL") as? String
        let trimmed = value?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        return trimmed.isEmpty ? nil : trimmed.replacingOccurrences(of: #"/+$"#, with: "", options: .regularExpression)
    }()

    /// Whether this build can send on this machine: what Settings shows the switch for.
    static let available = Usage.available(receiver: receiver, environment: ProcessInfo.processInfo.environment)

    private static let batchSize = 20
    private static let maxBuffered = 1_000
    private static let maxAttempts = 5

    private let queue = DispatchQueue(label: "com.lipflow.usage")
    private let session: URLSession = {
        let config = URLSessionConfiguration.ephemeral
        config.timeoutIntervalForRequest = 10
        config.httpCookieStorage = nil
        config.urlCache = nil
        return URLSession(configuration: config)
    }()
    private var buffer: [Usage.Event] = []
    private var failedBatch: [Usage.Event] = []
    private var attempts = 0
    private var failures = 0
    private var retryAt = Date.distantPast
    private var sending = false
    private var timer: DispatchSourceTimer?

    private init() {}

    private var version: String {
        Bundle.main.object(forInfoDictionaryKey: "CFBundleShortVersionString") as? String ?? "0.0.0"
    }

    private var arch: String {
        #if arch(arm64)
        return "arm64"
        #else
        return "x86_64"
        #endif
    }

    private var idURL: URL { Storage.home.appendingPathComponent("anonymous-id") }
    private var forgetURL: URL { Storage.home.appendingPathComponent("usage-forget-owed") }

    // MARK: recording

    /// Count an event. Dropped here unless the build can send, the notice was shown and sharing is on.
    func record(_ name: String, _ properties: [String: Usage.Value] = [:]) {
        guard Usage.shouldRecord(available: Self.available, noticeShown: Prefs.usageNoticeShown,
                                 shareUsage: Prefs.shareUsage),
              let listed = Usage.listed(name, properties) else { return }
        let event = Usage.Event(name: name, properties: listed)
        queue.async {
            self.buffer.append(event)
            if self.buffer.count > Self.maxBuffered { self.buffer.removeFirst(self.buffer.count - Self.maxBuffered) }
            self.startTimer()
        }
    }

    /// At launch: `app.launched`, and `app.updated` when another version ran last.
    func launched() {
        let previous = Prefs.lastVersion
        if let previous, previous != version {
            record("app.updated", ["from": .word(previous), "to": .word(version)])
        }
        Prefs.lastVersion = version
        record("app.launched")
        queue.async { self.startTimer() }  // a deletion owed from last time goes out now
    }

    // MARK: switching it off and on

    /// Share usage data turned off: drop what waits and ask the receiver to delete everything sent.
    func turnedOff() {
        queue.async {
            self.buffer = []
            self.failedBatch = []
            self.attempts = 0
            guard Self.available, FileManager.default.fileExists(atPath: self.idURL.path) else { return }
            Storage.ensureHome()
            FileManager.default.createFile(atPath: self.forgetURL.path, contents: Data())
            self.failures = 0
            self.retryAt = .distantPast
            self.startTimer()
        }
    }

    /// Before quitting: one last send, waiting at most a second.
    func flushBeforeQuit() {
        let done = DispatchSemaphore(value: 0)
        queue.async { self.tick { done.signal() } }
        _ = done.wait(timeout: .now() + 1)
    }

    // MARK: sending (queue only)

    private func startTimer() {
        guard timer == nil else { return }
        let t = DispatchSource.makeTimerSource(queue: queue)
        t.schedule(deadline: .now() + 1, repeating: 1)
        t.setEventHandler { [weak self] in self?.tick() }
        timer = t
        t.resume()
    }

    private func stopTimerIfIdle() {
        if buffer.isEmpty, failedBatch.isEmpty, !forgetOwed {
            timer?.cancel()
            timer = nil
        }
    }

    private var forgetOwed: Bool { FileManager.default.fileExists(atPath: forgetURL.path) }

    private func tick(_ completion: (() -> Void)? = nil) {
        guard !sending, Date() >= retryAt, let receiver = Self.receiver else {
            completion?()
            return
        }
        if forgetOwed {
            guard let install = installID(create: false) else {
                try? FileManager.default.removeItem(at: forgetURL)
                completion?()
                return
            }
            let body = try? JSONSerialization.data(withJSONObject: ["install": install])
            send(receiver + "/v1/forget", body) { ok in
                if ok {
                    try? FileManager.default.removeItem(at: self.forgetURL)
                    // A new id from here on: nothing sent later can be joined to what was deleted.
                    try? FileManager.default.removeItem(at: self.idURL)
                    self.failures = 0
                } else {
                    self.backOff()
                }
                self.stopTimerIfIdle()
                completion?()
            }
            return
        }
        // Nothing goes out while sharing is off (Settings can turn it off between record and send).
        guard Prefs.shareUsage else {
            buffer = []
            failedBatch = []
            stopTimerIfIdle()
            completion?()
            return
        }
        let batch: [Usage.Event]
        if !failedBatch.isEmpty {
            batch = failedBatch
        } else {
            batch = Array(buffer.prefix(Self.batchSize))
            buffer.removeFirst(batch.count)
        }
        guard !batch.isEmpty, let install = installID(create: true),
              let body = Usage.batch(install: install, version: version, arch: arch, events: batch)
        else {
            stopTimerIfIdle()
            completion?()
            return
        }
        send(receiver + "/v1/events", body) { ok in
            if ok {
                self.failedBatch = []
                self.attempts = 0
                self.failures = 0
            } else {
                self.attempts += 1
                self.failedBatch = self.attempts < Self.maxAttempts ? batch : []
                if self.attempts >= Self.maxAttempts {
                    Log.app.info("usage: dropped a batch of \(batch.count, privacy: .public) after \(Self.maxAttempts, privacy: .public) tries")
                    self.attempts = 0
                }
                self.backOff()
            }
            self.stopTimerIfIdle()
            completion?()
        }
    }

    private func backOff() {
        failures += 1
        retryAt = Date().addingTimeInterval(Usage.retryDelay(failures: failures, random: Double.random(in: 0..<1)))
    }

    private func send(_ url: String, _ body: Data?, _ done: @escaping (Bool) -> Void) {
        guard let url = URL(string: url), let body else {
            done(false)
            return
        }
        var request = URLRequest(url: url)
        request.httpMethod = "POST"
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        request.httpBody = body
        sending = true
        session.dataTask(with: request) { _, response, _ in
            let status = (response as? HTTPURLResponse)?.statusCode ?? 0
            self.queue.async {
                self.sending = false
                done((200..<300).contains(status))
            }
        }.resume()
    }

    /// The random id this install's counts go under, made on first use. Never derived from anything
    /// about you or this Mac.
    private func installID(create: Bool) -> String? {
        if let data = try? Data(contentsOf: idURL),
           let id = String(data: data, encoding: .utf8)?.trimmingCharacters(in: .whitespacesAndNewlines),
           UUID(uuidString: id) != nil {
            return id
        }
        guard create else { return nil }
        let id = UUID().uuidString.lowercased()
        Storage.ensureHome()
        do {
            try Data(id.utf8).write(to: idURL, options: .atomic)
            return id
        } catch {
            return nil
        }
    }
}

/// What the app tells you about usage counts (the README's "Usage data" says the same).
enum UsageNotice {
    static let short = "Which features get used and how dictation goes. Never your words or your camera."
    static let long = "Lipflow counts launches, dictations (how long, how many words, which cleanup) and errors, "
        + "under a random id, so we can see what works. It never sends the words you dictate, camera frames, "
        + "file names or window titles. Turning this off deletes what was sent. DO_NOT_TRACK=1 also turns it off."
}
