import Foundation

/// Anonymous usage counts, the way Studio sends them (its `StudioAnalytics.ts`): a fixed list of
/// events, each cut to the properties it may carry, sent in batches under a random install id to
/// Lipflow's own receiver (`infra/usage`, which holds the same list). Never the words you dictate,
/// never camera frames or crops, never file names or window titles. Pure Swift: the sending lives in
/// the app's `UsageReporter`.
public enum Usage {
    /// Every event the app can send and the only properties each may carry. Must equal
    /// `PROPERTIES` in `infra/usage/src/events.mjs` and the README's "Usage data" list.
    public static let events: [String: Set<String>] = [
        "app.launched": [],
        "app.updated": ["from", "to"],
        "dictation.started": ["trigger"],
        "dictation.completed": ["trigger", "durationMs", "frames", "words", "cleanup", "output", "latencyMs"],
        "dictation.cancelled": ["trigger"],
        "dictation.failed": ["trigger", "reason"],
        "app.error": ["where", "code"],
    ]

    /// A property value: a number, a boolean or one short word from the app's own vocabulary.
    public enum Value: Equatable, Sendable {
        case int(Int)
        case bool(Bool)
        case word(String)

        var json: Any {
            switch self {
            case .int(let n): return n
            case .bool(let b): return b
            case .word(let w): return w
            }
        }
    }

    public struct Event: Equatable, Sendable {
        public let id: String
        public let name: String
        public let at: String
        public let properties: [String: Value]

        public init(id: String = UUID().uuidString.lowercased(), name: String, at: Date = Date(),
                    properties: [String: Value]) {
            self.id = id
            self.name = name
            self.at = Usage.iso(at)
            self.properties = properties
        }
    }

    /// The event as it may be sent: nil when it isn't listed, else cut to its listed properties.
    /// A word that could be anything but a short token (a path, a sentence) is dropped too.
    public static func listed(_ name: String, _ properties: [String: Value]) -> [String: Value]? {
        guard let allowed = events[name] else { return nil }
        return properties.filter { key, value in
            guard allowed.contains(key) else { return false }
            if case .word(let w) = value { return isWord(w) }
            return true
        }
    }

    /// The receiver's rule: a short token, never a path or a line of text.
    public static func isWord(_ s: String) -> Bool {
        s.count <= 40 && s.range(of: #"^[A-Za-z0-9_.+-]*$"#, options: .regularExpression) != nil
    }

    // MARK: when anything may be sent

    /// An environment flag set to anything but empty, `0` or `false`.
    static func isSet(_ value: String?) -> Bool {
        guard let v = value?.trimmingCharacters(in: .whitespaces), !v.isEmpty else { return false }
        return !["0", "false"].contains(v.lowercased())
    }

    /// Whether this build may send on this machine at all: it was built with a receiver address, the
    /// machine hasn't opted out (`DO_NOT_TRACK`, or `LIPFLOW_TELEMETRY=0`), and it isn't a CI run.
    public static func available(receiver: String?, environment: [String: String]) -> Bool {
        guard let receiver, receiver.hasPrefix("https://") else { return false }
        if isSet(environment["DO_NOT_TRACK"]) || isSet(environment["CI"]) { return false }
        if let flag = environment["LIPFLOW_TELEMETRY"], !isSet(flag) { return false }
        return true
    }

    /// Whether an event made now is kept: the build and machine allow it, the first-launch notice
    /// has been shown (nothing counted before it is sent), and Share usage data is on.
    public static func shouldRecord(available: Bool, noticeShown: Bool, shareUsage: Bool) -> Bool {
        available && noticeShown && shareUsage
    }

    // MARK: the wire format (schema 1, as Studio's receiver)

    public static func batch(install: String, version: String, arch: String, events: [Event]) -> Data? {
        let body: [String: Any] = [
            "schema": 1,
            "install": install,
            "version": version,
            "platform": "darwin",
            "arch": arch,
            "mode": "mac-app",
            "events": events.map { event -> [String: Any] in
                var row: [String: Any] = ["id": event.id, "event": event.name, "at": event.at]
                if !event.properties.isEmpty {
                    row["properties"] = event.properties.mapValues(\.json)
                }
                return row
            },
        ]
        return try? JSONSerialization.data(withJSONObject: body, options: [.sortedKeys])
    }

    /// Delay before the next send after `failures` failed sends in a row: the ceiling doubles from
    /// 2 s to 5 minutes and the delay is a random point in its upper half (`random` in [0, 1)).
    public static func retryDelay(failures: Int, random: Double) -> TimeInterval {
        let ceiling = min(300, 2 * pow(2, Double(max(failures, 1) - 1)))
        return ceiling / 2 + ceiling / 2 * random
    }

    // MARK: the app's own vocabulary

    /// Why a dictation produced no text, from the HUD title the app shows.
    public static func reason(forProblem title: String) -> String {
        switch title {
        case "Too short": return "too_short"
        case "Can't see your face": return "no_face"
        case "No lip movement": return "no_lip_movement"
        case "Couldn't read that": return "nothing_read"
        case "Still loading": return "loading"
        case "Something went wrong": return "model_error"
        default: return "other"
        }
    }

    /// Which cleanup ran, from the cleaner's backend label ("apple (on-device)", "claude (…)", "basic").
    public static func cleanupKind(_ backend: String) -> String {
        if backend.hasPrefix("apple") { return "apple" }
        if backend.hasPrefix("claude") { return "claude" }
        return "rules"
    }

    /// How many words, counted, never the words.
    public static func wordCount(_ text: String) -> Int {
        text.split(whereSeparator: { $0.isWhitespace }).count
    }

    static func iso(_ date: Date) -> String {
        let f = ISO8601DateFormatter()
        f.formatOptions = [.withInternetDateTime, .withFractionalSeconds]
        return f.string(from: date)
    }
}
