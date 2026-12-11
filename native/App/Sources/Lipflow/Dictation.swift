import Foundation
import LipflowAppCore
import LipflowKit

struct DictationResult {
    let candidates: [String]
    let text: String
    let cleanup: String
    let duration: Double
    let latency: Double
    let crops: [UInt8]
    let frames: Int
}

enum DictationOutcome {
    case success(DictationResult)
    case problem(title: String, advice: String)
}

/// The lip reader and everything that runs on its queue: loading, live previews and the final read.
/// One serial "model" queue, as in the Python app, so Core ML never runs two jobs at once and a
/// preview can never overtake the final read. AppController paces the previews (PreviewPacer) so
/// one is rarely still running when the final read is queued.
final class Dictation: @unchecked Sendable {
    static let cropBytes = 96 * 96
    /// The encoder takes 8 to 1500 frames (25 fps).
    static let minFrames = 8
    static let maxFrames = 1500
    static let beam = 4  // beam 4: 26.1% WER at 0.99 s/clip; beam 10: 25.2% at 1.66 s (38 sentences)

    private let queue = DispatchQueue(label: "com.lipflow.model", qos: .userInitiated)
    private let clock: SessionClock
    private let cleaner = Cleaner()
    private var reader: LipReader?   // model queue only
    private var recent: [String] = []  // model queue only: what you dictated just before, for cleanup

    init(clock: SessionClock) {
        self.clock = clock
    }

    /// The compiled models: Lipflow.app/Contents/Resources/Models, or LIPFLOW_MODELS for development.
    static func modelsURL() -> URL? {
        if let custom = ProcessInfo.processInfo.environment["LIPFLOW_MODELS"], !custom.isEmpty {
            return URL(fileURLWithPath: custom, isDirectory: true)
        }
        guard let url = Bundle.main.resourceURL?.appendingPathComponent("Models", isDirectory: true),
              FileManager.default.fileExists(atPath: url.path) else { return nil }
        return url
    }

    /// Load and warm up the models (seconds it took, or the error).
    func load(_ done: @escaping @MainActor (Result<Double, Error>) -> Void) {
        queue.async {
            let start = Date()
            do {
                guard let url = Dictation.modelsURL() else {
                    throw AppError(message: "The lip-reading models are missing from Lipflow.app")
                }
                let reader = try LipReader(models: url, beam: Dictation.beam)
                try reader.warmup()
                self.reader = reader
                let seconds = Date().timeIntervalSince(start)
                Log.model.info("model ready in \(seconds, format: .fixed(precision: 1), privacy: .public) s")
                // Prepare the encoder's other lengths up to 10 s in the background; a real read
                // takes priority over it.
                reader.prewarm { result in
                    if case .success(let done) = result, !done.isEmpty {
                        let total = done.reduce(0) { $0 + $1.milliseconds } / 1000
                        Log.model.info("encoder prewarmed \(done.count, privacy: .public) lengths in \(total, format: .fixed(precision: 1), privacy: .public) s")
                    }
                }
                onMain { done(.success(seconds)) }
            } catch {
                Log.model.error("load: \(describe(error), privacy: .public)")
                onMain { done(.failure(error)) }
            }
        }
    }

    /// Greedy read of the recording so far, lowercased, or nil (stale, nothing yet, or an error),
    /// and the seconds it held the model queue when it ran the model (for PreviewPacer), else nil.
    /// A preview queued before the key was released finds the session clock moved and returns at
    /// once, so it never delays the final read.
    func preview(session: Int, recording: Recording, _ done: @escaping @MainActor (String?, Double?) -> Void) {
        queue.async {
            let start = ProcessInfo.processInfo.systemUptime
            var text: String?
            var ranModel = false
            defer {
                let result = text
                let cost = ranModel ? ProcessInfo.processInfo.systemUptime - start : nil
                onMain { done(result, cost) }
            }
            guard self.clock.current == session, let reader = self.reader else { return }
            guard let crops = recording.mouthCrops() else {
                text = "Can't see your face…"
                return
            }
            let count = min(crops.count / Dictation.cropBytes, Dictation.maxFrames)
            guard count >= Dictation.minFrames, self.clock.current == session else { return }
            do {
                ranModel = true
                let encoded = try reader.encode(crops: crops, count: count)
                let preview = reader.preview(encoded)
                if self.clock.current == session, !preview.isEmpty {
                    text = preview.lowercased()
                }
            } catch {
                Log.model.error("preview: \(describe(error), privacy: .public)")
            }
        }
    }

    /// Checks → mouth crops → encoder → 5-best beam search → cleanup.
    /// `progress` gets the raw top guess as soon as it is known; `tryIt` keeps the result out of the
    /// context for later dictations (onboarding practice).
    func finish(recording: Recording, tryIt: Bool,
                progress: @escaping @MainActor (String) -> Void,
                _ done: @escaping @MainActor (DictationOutcome) -> Void) {
        queue.async {
            let outcome = self.read(recording, tryIt: tryIt, progress: progress)
            onMain { done(outcome) }
        }
    }

    private func read(_ recording: Recording, tryIt: Bool, progress: @escaping @MainActor (String) -> Void) -> DictationOutcome {
        let start = Date()
        if let problem = ClipCheck.problem(duration: recording.duration, frames: recording.frameCount,
                                           faceRatio: recording.faceRatio, mouthOpen: recording.mouthOpen) {
            Log.model.info("skipped \(recording.duration, format: .fixed(precision: 1), privacy: .public) s clip: \(problem.title, privacy: .public)")
            return .problem(title: problem.title, advice: problem.advice)
        }
        guard let reader else {
            return .problem(title: "Still loading", advice: "The model is almost ready…")
        }
        do {
            // Only the frames since the last preview (and a short tail) are new work here.
            guard let crops = recording.mouthCrops() else {
                return .problem(title: "Can't see your face", advice: "Face the camera with your mouth in view")
            }
            // 60 s at 25 fps is the encoder's limit; the 0.4 s tail after a 60 s recording is dropped.
            let count = min(crops.count / Dictation.cropBytes, Dictation.maxFrames)
            guard count >= Dictation.minFrames else {
                return .problem(title: "Too short", advice: "Hold the key while you mouth the words")
            }
            let encoded = try reader.encode(crops: crops, count: count)
            let encodeSeconds = Date().timeIntervalSince(start)
            let candidates = try reader.read(encoded, nbest: 5)
                .filter { !$0.trimmingCharacters(in: .whitespaces).isEmpty }
            let beamSeconds = Date().timeIntervalSince(start) - encodeSeconds
            guard let top = candidates.first else {
                return .problem(title: "Couldn't read that", advice: "Try again, a little slower")
            }
            let lowered = top.lowercased()
            onMain { progress(lowered) }

            let context = tryIt ? "" : recent.suffix(3).joined(separator: " ")
            let cleaned = cleaner.clean(candidates, context: context)
            let latency = Date().timeIntervalSince(start)
            Log.model.info("clip \(recording.duration, format: .fixed(precision: 1), privacy: .public) s: encode \(encodeSeconds, format: .fixed(precision: 2), privacy: .public) s, beam \(beamSeconds, format: .fixed(precision: 2), privacy: .public) s, total \(latency, format: .fixed(precision: 2), privacy: .public) s, cleanup \(cleaned.backend, privacy: .public)")
            guard !cleaned.text.isEmpty else {
                return .problem(title: "Couldn't read that", advice: "Try again, a little slower")
            }
            if !tryIt {
                recent.append(cleaned.text)
                if recent.count > 10 { recent.removeFirst(recent.count - 10) }
            }
            return .success(DictationResult(candidates: candidates, text: cleaned.text, cleanup: cleaned.backend,
                                            duration: recording.duration, latency: latency,
                                            crops: Array(crops.prefix(count * Dictation.cropBytes)), frames: count))
        } catch {
            Log.model.error("read: \(describe(error), privacy: .public)")
            return .problem(title: "Something went wrong", advice: String(describe(error).prefix(80)))
        }
    }

    /// history.jsonl, plus the clip itself when "Keep my last 100 clips" is on.
    func remember(_ result: DictationResult) {
        queue.async {
            Storage.appendHistory(HistoryEntry(date: Date(), seconds: result.duration, raw: result.candidates,
                                               text: result.text, latency: result.latency, cleanup: result.cleanup))
            if Prefs.saveClips {
                Storage.keepClip(crops: result.crops, frames: result.frames, candidates: result.candidates,
                                 text: result.text)
            }
        }
    }
}
