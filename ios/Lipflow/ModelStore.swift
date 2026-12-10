import Foundation
import CoreML

actor ModelStore {
    private var model: MLModel?
    private var tokens: [String] = []
    private let directory = URL.documentsDirectory.appendingPathComponent("PersonalModel.mlmodelc")
    func load() throws {
        guard model == nil else { return }
        guard let bundled = Bundle.main.url(forResource: "VisualCTC", withExtension: "mlmodelc"),
              let vocab = Bundle.main.url(forResource: "tokens", withExtension: "json") else { throw failure("Model assets are missing. Run the Mac conversion script first.") }
        tokens = try JSONDecoder().decode([String].self, from: Data(contentsOf: vocab))
        let config = MLModelConfiguration()
        #if targetEnvironment(simulator)
        config.computeUnits = .cpuOnly
        #else
        config.computeUnits = .all
        #endif
        model = try MLModel(contentsOf: FileManager.default.fileExists(atPath: directory.path) ? directory : bundled, configuration: config)
    }
    func infer(crops: Data, count: Int) throws -> String {
        try load()
        let input = try LipDecode.tensor(crops, count: count)
        let result = try model!.prediction(from: MLDictionaryFeatureProvider(dictionary: ["video": input]))
        guard let logits = result.featureValue(for: "logits")?.multiArrayValue else { throw failure("The model did not return CTC logits.") }
        let vocab = logits.shape.last!.intValue
        guard vocab == tokens.count else { throw failure("Model vocabulary does not match Lipflow.") }
        var ids: [Int] = []
        for t in 0..<count {
            var best = 0, score = -Double.infinity
            for v in 0..<vocab {
                let s = logits[[0,NSNumber(value: t),NSNumber(value: v)]].doubleValue
                if s > score { best = v; score = s }
            }
            ids.append(best)
        }
        return LipDecode.text(ids, tokens: tokens)
    }
    /// Import a Mac-converted package, not raw PyTorch weights. Compile and validate before replacing.
    func importPersonal(_ url: URL) throws {
        try load()
        let access = url.startAccessingSecurityScopedResource()
        defer { if access { url.stopAccessingSecurityScopedResource() } }
        let compiled = try MLModel.compileModel(at: url)
        let candidate = try MLModel(contentsOf: compiled)
        let metadata = candidate.modelDescription.metadata[.creatorDefinedKey] as? [String:String]
        guard metadata?["lipflow.format"] == "visual-ctc-v1", metadata?["lipflow.personalized"] == "true",
              candidate.modelDescription.inputDescriptionsByName["video"] != nil,
              candidate.modelDescription.outputDescriptionsByName["logits"]?.multiArrayConstraint?.shape.last?.intValue == tokens.count else { throw failure("Choose a personalized VisualCTC package exported by ios/tools/convert.py.") }
        let staging = directory.deletingLastPathComponent().appendingPathComponent(UUID().uuidString+".mlmodelc")
        try FileManager.default.copyItem(at: compiled, to: staging)
        if FileManager.default.fileExists(atPath: directory.path) { _ = try FileManager.default.replaceItemAt(directory, withItemAt: staging) }
        else { try FileManager.default.moveItem(at: staging, to: directory) }
        model = nil; try load()
    }
    func reset() throws { if FileManager.default.fileExists(atPath: directory.path) { try FileManager.default.removeItem(at: directory) }; model = nil }
    private func failure(_ text: String) -> NSError { NSError(domain: "Lipflow", code: 3, userInfo: [NSLocalizedDescriptionKey: text]) }
}
