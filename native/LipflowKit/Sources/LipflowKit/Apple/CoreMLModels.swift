#if canImport(CoreML)
import CoreML
import Foundation
import OSLog

/// The three Core ML models of `native/export/export_coreml.py` (see DESIGN.md, "Model contract").
public final class CoreMLModels {
    public static let encoderName = "LipflowEncoder"
    public static let decoderName = "LipflowDecoder"
    public static let lmName = "LipflowLM"

    public let folder: URL
    public let decoder: MLModel
    public let lm: MLModel

    /// The encoder model. Its predictions are serialised (`encoderLock`): `encode` and `prewarm`
    /// may be called from different threads.
    public var encoder: MLModel { encoderLock.withLock { _encoder } }
    /// The encoder's compute units (`.cpuOnly` after a fallback).
    public var encoderUnits: MLComputeUnits { encoderLock.withLock { _encoderUnits } }

    // The encoder takes enumerated lengths (EncoderBuckets), so the Neural Engine can run it. The
    // old flexible-length encoder aborted inside MPSGraph on GPU-enabled configurations, and a
    // Swift catch cannot recover from SIGABRT: keep the Neural Engine eligible without enabling Metal.
    public static let defaultEncoderUnits: MLComputeUnits = .cpuAndNeuralEngine

    private var _encoder: MLModel
    private var _encoderUnits: MLComputeUnits
    private let encoderLock = NSLock()
    private var warmBuckets = Set<Int>()   // buckets the encoder has run at (guarded by encoderLock)
    private let waitingLock = NSLock()
    private var waitingEncodes = 0         // real encodes waiting for or holding encoderLock

    private static let log = Logger(subsystem: "com.lipflow", category: "CoreML")

    /// Loads compiled models (or compiles source models in place of bundled compiled models).
    /// Decoder and LM use the CPU for their many small prediction steps.
    public init(folder: URL, encoderUnits: MLComputeUnits = CoreMLModels.defaultEncoderUnits) throws {
        self.folder = folder
        let loaded = try Self.withCPUFallback(from: encoderUnits) { units in
            (try Self.load(Self.encoderName, in: folder, units: units), units)
        }
        _encoder = loaded.0
        _encoderUnits = loaded.1
        decoder = try Self.load(Self.decoderName, in: folder, units: .cpuOnly)
        lm = try Self.load(Self.lmName, in: folder, units: .cpuOnly)
    }

    static func withCPUFallback<T>(from units: MLComputeUnits, _ attempt: (MLComputeUnits) throws -> T) throws -> T {
        do {
            return try attempt(units)
        } catch where units != .cpuOnly {
            log.error("Encoder failed with compute units \(units.rawValue): \(error.localizedDescription, privacy: .public). Retrying on CPU.")
            return try attempt(.cpuOnly)
        }
    }

    /// Reload the encoder on different compute units.
    public func reloadEncoder(units: MLComputeUnits) throws {
        try encoderLock.withLock { try reloadEncoderLocked(units: units) }
    }

    private func reloadEncoderLocked(units: MLComputeUnits) throws {
        _encoder = try CoreMLModels.load(CoreMLModels.encoderName, in: folder, units: units)
        _encoderUnits = units
        warmBuckets.removeAll()
    }

    /// The compiled model's URL: `<name>.mlmodelc` if present, else `<name>.mlpackage` / `.mlmodel`
    /// compiled now (into a temporary folder, once per process).
    public static func compiledURL(_ name: String, in folder: URL) throws -> URL {
        let fm = FileManager.default
        let compiled = folder.appendingPathComponent("\(name).mlmodelc")
        if fm.fileExists(atPath: compiled.path) { return compiled }
        compileLock.lock()
        defer { compileLock.unlock() }
        if let done = compiledCache[name + "|" + folder.path] { return done }
        for ext in ["mlpackage", "mlmodel"] {
            let source = folder.appendingPathComponent("\(name).\(ext)")
            if fm.fileExists(atPath: source.path) {
                let url = try MLModel.compileModel(at: source)
                compiledCache[name + "|" + folder.path] = url
                return url
            }
        }
        throw LipflowError.model("no \(name).mlmodelc or .mlpackage in \(folder.path)")
    }

    private static let compileLock = NSLock()
    private static var compiledCache: [String: URL] = [:]

    public static func load(_ name: String, in folder: URL, units: MLComputeUnits) throws -> MLModel {
        let config = MLModelConfiguration()
        config.computeUnits = units
        return try MLModel(contentsOf: compiledURL(name, in: folder), configuration: config)
    }

    // MARK: - Encoder

    /// The encoder's outputs for `count` 96x96 crops: CTC log-probabilities (`count x V`) and the
    /// decoder's cross-attention keys/values `mem_kv` (12, 12, count, 64), contiguous, plus the bucket
    /// the clip was padded to. The model runs at that bucket (`EncoderBuckets`): the crops are
    /// normalised and padded with 0.0, `length` = count masks the padding, and the outputs are cut
    /// back to `count` frames in one copy each.
    public func encode(crops: [UInt8], count: Int) throws -> (ctcLogp: [Float], vocab: Int, memKV: MLMultiArray, bucket: Int) {
        guard let bucket = EncoderBuckets.bucket(for: count) else {
            throw LipflowError.badInput("the encoder takes \(EncoderBuckets.minFrames) to \(EncoderBuckets.maxFrames) frames, got \(count)")
        }
        let input = try Self.encoderInput(crops: crops, count: count, length: count, bucket: bucket)
        waitingLock.withLock { waitingEncodes += 1 }
        defer { waitingLock.withLock { waitingEncodes -= 1 } }
        let out = try encoderLock.withLock {
            try predictLocked(input, bucket: bucket) { try Self.encoderOutputs($0, count: count, bucket: bucket) }
        }
        return (out.ctcLogp, out.vocab, out.memKV, bucket)
    }

    /// Runs the encoder once at `bucket` (on zero frames) unless it already ran at that length, so
    /// Core ML prepares that shape for the Neural Engine before a real clip needs it. Returns the
    /// milliseconds it took, or nil when there was nothing to do (already run, or the encoder is on
    /// the CPU only, which needs no per-shape preparation).
    public func prewarm(bucket: Int) throws -> Double? {
        guard EncoderBuckets.sizes.contains(bucket) else {
            throw LipflowError.badInput("\(bucket) is not one of the encoder's lengths \(EncoderBuckets.sizes)")
        }
        return try encoderLock.withLock {
            guard !warmBuckets.contains(bucket), _encoderUnits != .cpuOnly else { return nil }
            let input = try Self.encoderInput(crops: [], count: 0, length: bucket, bucket: bucket)
            let start = DispatchTime.now()
            try predictLocked(input, bucket: bucket) { _ in }   // the outputs of zero frames don't matter
            return Double(DispatchTime.now().uptimeNanoseconds - start.uptimeNanoseconds) / 1e6
        }
    }

    /// True while a real `encode` is waiting for the encoder or running: background prewarming
    /// yields to it between buckets.
    public var encodeWaiting: Bool { waitingLock.withLock { waitingEncodes > 0 } }

    /// The encoder's inputs: `frames` (1, 1, bucket, 88, 88), the first `count` normalised crops then
    /// 0.0, and `length` (1,) int32.
    static func encoderInput(crops: [UInt8], count: Int, length: Int, bucket: Int) throws -> MLFeatureProvider {
        let side = Normalize.size
        let frames = try MultiArray.filledFloat32(shape: [1, 1, bucket, side, side], fill: { store in
            Normalize.fill(crops, count: count, paddedTo: bucket, store: store)
        })
        let lengthArray = try MultiArray.int32([Int32(length)], shape: [1])
        return try MLDictionaryFeatureProvider(dictionary: [
            "frames": MLFeatureValue(multiArray: frames),
            "length": MLFeatureValue(multiArray: lengthArray),
        ])
    }

    /// One prediction at `bucket`, its outputs passed through `read`; an error from either retries
    /// on the CPU (`withCPUFallback`). Call with encoderLock held.
    private func predictLocked<T>(_ input: MLFeatureProvider, bucket: Int,
                                  _ read: (MLFeatureProvider) throws -> T) throws -> T {
        let out = try Self.withCPUFallback(from: _encoderUnits) { units in
            if units != _encoderUnits { try reloadEncoderLocked(units: units) }
            return try read(try _encoder.prediction(from: input))
        }
        warmBuckets.insert(bucket)
        return out
    }

    private static func encoderOutputs(_ out: MLFeatureProvider, count: Int, bucket: Int) throws
        -> (ctcLogp: [Float], vocab: Int, memKV: MLMultiArray) {
        guard let ctc = out.featureValue(for: "ctc_logp")?.multiArrayValue,
              let mem = out.featureValue(for: "mem_kv")?.multiArrayValue else {
            throw LipflowError.model("encoder outputs ctc_logp / mem_kv missing")
        }
        let shape = ctc.shape.map { $0.intValue }
        guard shape.count == 3, shape[0] == 1, shape[1] == bucket else {
            throw LipflowError.model("ctc_logp has shape \(shape), expected (1, \(bucket), V)")
        }
        let memoryShape = mem.shape.map { $0.intValue }
        guard memoryShape == [12, 12, bucket, 64] else {
            throw LipflowError.model("mem_kv has shape \(memoryShape), expected (12, 12, \(bucket), 64)")
        }
        // Rows from `count` on are padding: dropped here, and never checked.
        let logp = MultiArray.prefix(ctc, axis: 1, keep: count)
        let memory = try MultiArray.prefixArray(mem, axis: 2, keep: count)
        guard logp.allSatisfy(\.isFinite), MultiArray.allFinite(memory) else {
            throw LipflowError.model("encoder produced non-finite outputs")
        }
        return (logp, shape[2], memory)
    }
}

/// One step model's share of a beam search (BeamProfile): calls, seconds in `step` (input packing,
/// prediction, output copy) and seconds of that inside `MLModel.prediction`.
public struct StepTiming {
    public var calls = 0
    public var stepSeconds = 0.0
    public var predictSeconds = 0.0

    mutating func add(start: DispatchTime, predictStart: DispatchTime, predictEnd: DispatchTime) {
        let now = DispatchTime.now().uptimeNanoseconds
        calls += 1
        stepSeconds += Double(now - start.uptimeNanoseconds) / 1e9
        predictSeconds += Double(predictEnd.uptimeNanoseconds - predictStart.uptimeNanoseconds) / 1e9
    }
}

/// The attention decoder as a `StepModel`, for one utterance (`mem_kv` from the encoder).
public final class CoreMLDecoder: StepModel {
    public let model: MLModel
    public let memKV: MLMultiArray
    public let vocab: Int
    public let cacheSlices = 12, cacheHeads = 12, cacheDim = 64  // 6 layers x (K, V), 12 heads, d_k 64
    /// Calls, seconds in `step` and seconds of that inside Core ML's prediction (BeamProfile).
    public private(set) var timing = StepTiming()

    public init(model: MLModel, memKV: MLMultiArray, vocab: Int) {
        self.model = model
        self.memKV = memKV
        self.vocab = vocab
    }

    public func step(tokens: [Int32], position: Int, cache: KVCache) throws -> StepOutput {
        let start = DispatchTime.now()
        let B = tokens.count
        let P = max(cache.length, 1)  // step 0: one padding slot
        let token = try MultiArray.int32(tokens, shape: [B, 1])
        let pos = try MultiArray.int32([Int32(position)], shape: [1])
        let selfKV = try MultiArray.float32(shape: [cacheSlices, B, cacheHeads, P, cacheDim]) { cache.write(into: $0) }
        let selfMask = try MultiArray.float32(cache.mask, shape: [1, P])
        let features: [String: Any] = [
            "token": MLFeatureValue(multiArray: token),
            "pos": MLFeatureValue(multiArray: pos),
            "self_kv": MLFeatureValue(multiArray: selfKV),
            "self_mask": MLFeatureValue(multiArray: selfMask),
            "mem_kv": MLFeatureValue(multiArray: memKV),
        ]
        let provider = try MLDictionaryFeatureProvider(dictionary: features)
        let predictStart = DispatchTime.now()
        let out = try model.prediction(from: provider)
        let predictEnd = DispatchTime.now()
        let result = try stepOutput(out, batch: B, vocab: vocab, kvCount: cacheSlices * B * cacheHeads * cacheDim, name: "decoder")
        timing.add(start: start, predictStart: predictStart, predictEnd: predictEnd)
        return result
    }
}

/// The Transformer LM as a `StepModel` (no position input, no encoder memory).
public final class CoreMLLM: StepModel {
    public let model: MLModel
    public let vocab: Int
    public let cacheSlices = 32, cacheHeads = 8, cacheDim = 64  // 16 layers x (K, V), 8 heads, d_k 64
    /// Calls, seconds in `step` and seconds of that inside Core ML's prediction (BeamProfile).
    public private(set) var timing = StepTiming()

    public init(model: MLModel, vocab: Int) {
        self.model = model
        self.vocab = vocab
    }

    public func step(tokens: [Int32], position: Int, cache: KVCache) throws -> StepOutput {
        let start = DispatchTime.now()
        let B = tokens.count
        let P = max(cache.length, 1)  // step 0: one padding slot
        let token = try MultiArray.int32(tokens, shape: [B, 1])
        let selfKV = try MultiArray.float32(shape: [cacheSlices, B, cacheHeads, P, cacheDim]) { cache.write(into: $0) }
        let selfMask = try MultiArray.float32(cache.mask, shape: [1, P])
        let features: [String: Any] = [
            "token": MLFeatureValue(multiArray: token),
            "self_kv": MLFeatureValue(multiArray: selfKV),
            "self_mask": MLFeatureValue(multiArray: selfMask),
        ]
        let provider = try MLDictionaryFeatureProvider(dictionary: features)
        let predictStart = DispatchTime.now()
        let out = try model.prediction(from: provider)
        let predictEnd = DispatchTime.now()
        let result = try stepOutput(out, batch: B, vocab: vocab, kvCount: cacheSlices * B * cacheHeads * cacheDim, name: "LM")
        timing.add(start: start, predictStart: predictStart, predictEnd: predictEnd)
        return result
    }
}

// MARK: - Diagnostics

extension CoreMLModels {
    /// "CPU", "CPU + Neural Engine", "CPU + GPU" or "all" (logs and the benchmark).
    public static func name(of units: MLComputeUnits) -> String {
        switch units {
        case .cpuOnly: return "CPU"
        case .cpuAndGPU: return "CPU + GPU"
        case .cpuAndNeuralEngine: return "CPU + Neural Engine"
        case .all: return "all"
        @unknown default: return "units \(units.rawValue)"
        }
    }

    /// Where Core ML plans to run model `name` on `units`: each device's share of the estimated
    /// cost of its operations, largest first, e.g. "Neural Engine 97%, CPU 3%" (for the encoder,
    /// at its default length). Nil when Core ML can't tell: not an ML program, no cost estimates,
    /// or an error. Reads the compiled model; can take a few seconds, so call it off the model queue.
    @available(macOS 14.4, iOS 17.4, *)
    public static func computePlan(of name: String, in folder: URL, units: MLComputeUnits) async -> String? {
        let config = MLModelConfiguration()
        config.computeUnits = units
        guard let url = try? compiledURL(name, in: folder),
              let plan = try? await MLComputePlan.load(contentsOf: url, configuration: config),
              case let .program(program) = plan.modelStructure,
              let main = program.functions["main"] else { return nil }
        var cost: [String: Double] = [:]
        for op in main.block.operations {
            guard let device = plan.deviceUsage(for: op)?.preferred else { continue }
            let key: String
            switch device {
            case .cpu: key = "CPU"
            case .gpu: key = "GPU"
            case .neuralEngine: key = "Neural Engine"
            @unknown default: key = "other"
            }
            cost[key, default: 0] += plan.estimatedCost(of: op)?.weight ?? 0
        }
        let total = cost.values.reduce(0, +)
        guard total > 0 else { return nil }
        return cost.sorted { $0.value > $1.value }
            .map { "\($0.key) \(Int(($0.value / total * 100).rounded()))%" }
            .joined(separator: ", ")
    }
}

private func stepOutput(_ out: MLFeatureProvider, batch B: Int, vocab: Int, kvCount: Int, name: String) throws -> StepOutput {
    guard let logp = out.featureValue(for: "logp")?.multiArrayValue,
          let newKV = out.featureValue(for: "new_kv")?.multiArrayValue else {
        throw LipflowError.model("\(name) outputs logp / new_kv missing")
    }
    let l = MultiArray.floats(logp), kv = MultiArray.floats(newKV)
    guard l.count == B * vocab, kv.count == kvCount else {
        throw LipflowError.model("\(name) returned logp \(logp.shape) / new_kv \(newKV.shape) for batch \(B)")
    }
    return StepOutput(logp: l, newKV: kv)
}
#endif
