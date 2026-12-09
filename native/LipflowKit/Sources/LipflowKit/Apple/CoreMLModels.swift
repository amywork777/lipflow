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
    public private(set) var encoder: MLModel
    public let decoder: MLModel
    public let lm: MLModel
    public private(set) var encoderUnits: MLComputeUnits

    // The flexible-shape encoder can abort inside MPSGraph on GPU-enabled configurations.
    // A Swift catch cannot recover from SIGABRT. Keep the ANE eligible without enabling Metal.
    public static let defaultEncoderUnits: MLComputeUnits = .cpuAndNeuralEngine

    private static let log = Logger(subsystem: "com.lipflow", category: "CoreML")

    /// Loads compiled models (or compiles source models in place of bundled compiled models).
    /// Decoder and LM use the CPU for their many small prediction steps.
    public init(folder: URL, encoderUnits: MLComputeUnits = CoreMLModels.defaultEncoderUnits) throws {
        self.folder = folder
        let loaded = try Self.withCPUFallback(from: encoderUnits) { units in
            (try Self.load(Self.encoderName, in: folder, units: units), units)
        }
        encoder = loaded.0
        self.encoderUnits = loaded.1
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
        encoder = try CoreMLModels.load(CoreMLModels.encoderName, in: folder, units: units)
        encoderUnits = units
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
    /// decoder's cross-attention keys/values `mem_kv` (12, 12, T, 64), copied contiguous.
    public func encode(crops: [UInt8], count: Int) throws -> (ctcLogp: [Float], vocab: Int, memKV: MLMultiArray) {
        let side = Normalize.size
        let frames = try MultiArray.filledFloat32(shape: [1, 1, count, side, side], fill: { store in
            Normalize.fill(crops, count: count, store: store)
        })
        let input = try MLDictionaryFeatureProvider(dictionary: ["frames": MLFeatureValue(multiArray: frames)])
        return try Self.withCPUFallback(from: encoderUnits) { units in
            if units != encoderUnits { try reloadEncoder(units: units) }
            return try predictEncoder(input, count: count)
        }
    }

    private func predictEncoder(_ input: MLFeatureProvider, count: Int) throws
        -> (ctcLogp: [Float], vocab: Int, memKV: MLMultiArray) {
        let out = try encoder.prediction(from: input)
        guard let ctc = out.featureValue(for: "ctc_logp")?.multiArrayValue,
              let mem = out.featureValue(for: "mem_kv")?.multiArrayValue else {
            throw LipflowError.model("encoder outputs ctc_logp / mem_kv missing")
        }
        let shape = ctc.shape.map { $0.intValue }
        guard shape.count == 3, shape[1] == count else {
            throw LipflowError.model("ctc_logp has shape \(shape), expected (1, \(count), V)")
        }
        let memoryShape = mem.shape.map { $0.intValue }
        guard memoryShape == [12, 12, count, 64] else {
            throw LipflowError.model("mem_kv has unexpected shape \(memoryShape)")
        }
        let logp = MultiArray.floats(ctc)
        let memory = MultiArray.floats(mem)
        guard logp.allSatisfy(\.isFinite), memory.allSatisfy(\.isFinite) else {
            throw LipflowError.model("encoder produced non-finite outputs")
        }
        return (logp, shape[2], try MultiArray.float32(memory, shape: memoryShape))
    }
}

/// The attention decoder as a `StepModel`, for one utterance (`mem_kv` from the encoder).
public final class CoreMLDecoder: StepModel {
    public let model: MLModel
    public let memKV: MLMultiArray
    public let vocab: Int
    public let cacheSlices = 12, cacheHeads = 12, cacheDim = 64  // 6 layers x (K, V), 12 heads, d_k 64

    public init(model: MLModel, memKV: MLMultiArray, vocab: Int) {
        self.model = model
        self.memKV = memKV
        self.vocab = vocab
    }

    public func step(tokens: [Int32], position: Int, cache: KVCache) throws -> StepOutput {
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
        let out = try model.prediction(from: provider)
        return try stepOutput(out, batch: B, vocab: vocab, kvCount: cacheSlices * B * cacheHeads * cacheDim, name: "decoder")
    }
}

/// The Transformer LM as a `StepModel` (no position input, no encoder memory).
public final class CoreMLLM: StepModel {
    public let model: MLModel
    public let vocab: Int
    public let cacheSlices = 32, cacheHeads = 8, cacheDim = 64  // 16 layers x (K, V), 8 heads, d_k 64

    public init(model: MLModel, vocab: Int) {
        self.model = model
        self.vocab = vocab
    }

    public func step(tokens: [Int32], position: Int, cache: KVCache) throws -> StepOutput {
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
        let out = try model.prediction(from: provider)
        return try stepOutput(out, batch: B, vocab: vocab, kvCount: cacheSlices * B * cacheHeads * cacheDim, name: "LM")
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
