import Foundation
import LipflowAppCore
import Security
#if canImport(FoundationModels)
import FoundationModels
#endif

/// Turns the lip reader's n-best list into the sentence that gets pasted. Runs on the model queue.
///
/// 1. Apple Intelligence (macOS 26, on device) with the small prompt, kept to the lip reader's own
///    words (`within_guesses`, at most one word changed), as the Python app does for small models.
/// 2. Claude, when you saved an API key: raw HTTPS, 10 s timeout.
/// 3. The offline rules (`basic_cleanup`): always the fallback, so a dictation is never lost.
final class Cleaner: @unchecked Sendable {
    struct Output {
        let text: String
        /// For history.jsonl, e.g. "claude (claude-opus-5-5)" or "basic".
        let backend: String
    }

    static func backend(for choice: CleanupChoice) -> CleanupBackend {
        CleanupBackend.resolve(choice, appleAvailable: AppleCleanup.isAvailable, hasClaudeKey: ClaudeKey.isSet)
    }

    /// For the menu: "Automatic · Apple Intelligence".
    static func summary(for choice: CleanupChoice) -> String {
        let resolved = Cleaner.backend(for: choice)
        switch choice {
        case .automatic: return "Automatic · \(resolved.title)"
        case .off: return "Off · basic rules"
        case .apple, .claude:
            return resolved == .basic ? "\(choice.title) unavailable · basic rules" : choice.title
        }
    }

    /// When a dictation starts, the cleanup (the last step before the paste) gets ready while you
    /// talk instead of after you let go: Apple's model loads and reads its instructions, or the
    /// connection to Claude is opened.
    static func prepareForNextClean() {
        switch backend(for: Prefs.cleanup) {
        case .apple: AppleCleanup.prepare(instructions: Prompts.smallInstructions)
        case .claude: ClaudeClient.warmUp()
        case .basic: break
        }
    }

    func clean(_ raw: [String], context: String) -> Output {
        let words = Storage.loadWords()
        let candidates = TextRules.prepare(raw, words: words)
        guard let top = candidates.first else { return Output(text: "", backend: "none") }
        var text: String?
        var used = "basic"
        switch Cleaner.backend(for: Prefs.cleanup) {
        case .apple:
            text = apple(candidates, words: words)
            used = "apple (on-device)"
        case .claude:
            text = claude(candidates, context: context, words: words)
            used = "claude (\(ClaudeAPI.model))"
        case .basic:
            break
        }
        if text == nil { used = "basic" }
        let chosen = (text ?? TextRules.basicCleanup(top)).trimmingCharacters(in: .whitespacesAndNewlines)
        return Output(text: Vocab.applyCase(chosen, words: words), backend: used)
    }

    private func apple(_ candidates: [String], words: [String]) -> String? {
        let instructions = Prompts.smallInstructions
        let prompt = Prompts.smallUser(candidates: candidates, words: words)
        guard let reply = waitFor(timeout: 8, { await AppleCleanup.respond(instructions: instructions, prompt: prompt) })
        else { return nil }
        let out = TextRules.firstLine(of: reply)
        // A small model that invents words is worse than no model (measured on real dictations).
        guard !out.isEmpty, !TextRules.isAllUpper(out),
              TextRules.withinGuesses(out, candidates: candidates, strict: false, maxEdits: 1) else {
            Log.cleanup.info("apple: reply rejected, using basic rules")
            return nil
        }
        return TextRules.fixCase(out)
    }

    private func claude(_ candidates: [String], context: String, words: [String]) -> String? {
        guard let key = ClaudeKey.current else { return nil }
        let prompt = Prompts.user(candidates: candidates, context: context, words: words)
        return waitFor(timeout: ClaudeAPI.timeout + 1) {
            await ClaudeClient.complete(system: Prompts.system, prompt: prompt, apiKey: key)
        }
    }
}

enum ClaudeClient {
    /// Opens the HTTPS connection (or keeps it open) so the request after you let go skips DNS,
    /// TCP and TLS: roughly 0.1 s on a home network after a pause, more on a slow one. URLSession
    /// reuses the connection for `complete`. A HEAD without the key: nothing is sent or billed,
    /// and the "405 Method Not Allowed" it gets back is expected.
    static func warmUp() {
        var request = URLRequest(url: ClaudeAPI.endpoint, timeoutInterval: 5)
        request.httpMethod = "HEAD"
        URLSession.shared.dataTask(with: request) { _, _, _ in }.resume()
    }

    /// `POST /v1/messages`; nil on any error, refusal or timeout (the caller falls back to the rules).
    static func complete(system: String, prompt: String, apiKey: String) async -> String? {
        var request = URLRequest(url: ClaudeAPI.endpoint, timeoutInterval: ClaudeAPI.timeout)
        request.httpMethod = "POST"
        for (field, value) in ClaudeAPI.headers(apiKey: apiKey) {
            request.setValue(value, forHTTPHeaderField: field)
        }
        request.httpBody = ClaudeAPI.body(system: system, prompt: prompt)
        do {
            let (data, response) = try await URLSession.shared.data(for: request)
            guard let http = response as? HTTPURLResponse else { return nil }
            guard (200..<300).contains(http.statusCode) else {
                let detail = String(data: data.prefix(300), encoding: .utf8) ?? ""
                Log.cleanup.error("claude: HTTP \(http.statusCode, privacy: .public) \(detail, privacy: .public)")
                return nil
            }
            return ClaudeAPI.text(fromResponse: data)
        } catch {
            Log.cleanup.error("claude: \(error.localizedDescription, privacy: .public)")
            return nil
        }
    }
}

/// Apple's on-device model (Foundation Models framework, macOS 26 with Apple Intelligence on).
enum AppleCleanup {
    static var isAvailable: Bool {
        #if canImport(FoundationModels)
        if #available(macOS 26.0, *) {
            return AppleModel.isAvailable
        }
        #endif
        return false
    }

    static func respond(instructions: String, prompt: String) async -> String? {
        #if canImport(FoundationModels)
        if #available(macOS 26.0, *) {
            return await AppleModel.respond(instructions: instructions, prompt: prompt)
        }
        #endif
        return nil
    }

    static func prepare(instructions: String) {
        #if canImport(FoundationModels)
        if #available(macOS 26.0, *) {
            AppleModel.prepare(instructions: instructions)
        }
        #endif
    }
}

#if canImport(FoundationModels)
@available(macOS 26.0, *)
enum AppleModel {
    static var isAvailable: Bool {
        if case .available = SystemLanguageModel.default.availability { return true }
        return false
    }

    /// A session made at the start of the dictation, already prewarmed, with the instructions it
    /// was made with. Used once: each cleanup starts from a fresh transcript, as before.
    private static let prepared = Locked<(instructions: String, session: LanguageModelSession)?>(nil)

    static func prepare(instructions: String) {
        let session = LanguageModelSession(instructions: instructions)
        session.prewarm()  // loads the model and processes the instructions in the background
        prepared.set((instructions, session))
    }

    static func respond(instructions: String, prompt: String) async -> String? {
        do {
            // VERIFY: LanguageModelSession(instructions: String) and GenerationOptions(temperature:)
            // as named in the shipping macOS 26 SDK.
            let ready = prepared.mutate { value -> LanguageModelSession? in
                defer { value = nil }
                return value?.instructions == instructions ? value?.session : nil
            }
            let session = ready ?? LanguageModelSession(instructions: instructions)
            let response = try await session.respond(to: prompt, options: GenerationOptions(temperature: 0))
            return response.content
        } catch {
            Log.cleanup.error("apple: \(error.localizedDescription, privacy: .public)")
            return nil
        }
    }
}
#endif

/// The Claude API key, in the login Keychain (never in UserDefaults or a file).
enum ClaudeKey {
    private static let account = "anthropic-api-key"
    /// nil: not looked up yet. Avoids a Keychain read for every menu redraw.
    private static let cache = Locked<String??>(nil)

    static var current: String? {
        if let cached = cache.get() { return cached }
        let value = Keychain.read(account: account)
        cache.set(.some(value))
        return value
    }

    static var isSet: Bool { current != nil }

    @discardableResult
    static func save(_ key: String) -> Bool {
        let trimmed = key.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return false }
        let ok = Keychain.write(trimmed, account: account)
        cache.set(nil)
        return ok
    }

    static func remove() {
        Keychain.delete(account: account)
        cache.set(.some(nil))
    }
}

enum Keychain {
    private static let service = "com.lipflow.app"

    private static func query(account: String) -> [String: Any] {
        [
            kSecClass as String: kSecClassGenericPassword,
            kSecAttrService as String: service,
            kSecAttrAccount as String: account,
        ]
    }

    static func read(account: String) -> String? {
        var q = query(account: account)
        q[kSecReturnData as String] = true
        q[kSecMatchLimit as String] = kSecMatchLimitOne
        var item: CFTypeRef?
        guard SecItemCopyMatching(q as CFDictionary, &item) == errSecSuccess,
              let data = item as? Data,
              let value = String(data: data, encoding: .utf8), !value.isEmpty else { return nil }
        return value
    }

    static func write(_ value: String, account: String) -> Bool {
        let data = Data(value.utf8)
        let status = SecItemUpdate(query(account: account) as CFDictionary,
                                   [kSecValueData as String: data] as CFDictionary)
        if status == errSecSuccess { return true }
        guard status == errSecItemNotFound else {
            Log.app.error("keychain update: \(status, privacy: .public)")
            return false
        }
        var add = query(account: account)
        add[kSecValueData as String] = data
        add[kSecAttrAccessible as String] = kSecAttrAccessibleAfterFirstUnlockThisDeviceOnly
        add[kSecAttrLabel as String] = "Lipflow: Claude API key"
        let added = SecItemAdd(add as CFDictionary, nil)
        if added != errSecSuccess { Log.app.error("keychain add: \(added, privacy: .public)") }
        return added == errSecSuccess
    }

    static func delete(account: String) {
        SecItemDelete(query(account: account) as CFDictionary)
    }
}
