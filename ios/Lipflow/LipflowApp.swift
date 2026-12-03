import SwiftUI
import AVFoundation
import AppIntents
import UniformTypeIdentifiers

@MainActor final class Flow: ObservableObject {
    static let shared = Flow()
    @Published var recording = false
    @Published var busy = false
    @Published var message = "Tap Record, mouth your words, then tap Stop."
    @Published var text = ""
    @Published var ready = false
    @Published var personal = false
    @Published var experimentalMotion = false
    private let motion = HeadphoneTrigger()
    private var lastClip: (Data, Int)?
    func updateMotion() {
        motion.onCapture = { [weak self] start in
            guard let self else { return }
            if start { self.begin() } else { self.stop() }
        }
        if experimentalMotion && ready {
            if !motion.start() { message = "Compatible AirPods motion is unavailable." }
        } else { motion.stop() }
    }
    var hasClip: Bool { lastClip != nil }
    func saveClip() {
        guard let (data, count) = lastClip else { return }
        do {
            let directory = URL.documentsDirectory.appendingPathComponent("Evaluation/" + UUID().uuidString, isDirectory: true)
            try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
            do {
                try data.write(to: directory.appendingPathComponent("clip.roi"), options: .atomic)
                let metadata: [String: Any] = ["createdAt": ISO8601DateFormatter().string(from: Date()), "transcript": text,
                    "frames": count, "width": 96, "height": 96, "fps": 25, "format": "uint8 grayscale THW", "model": personal ? "personal" : "stock-int8", "decoder": "greedy-ctc", "inputCrop": 88, "cropOffset": 4]
                try JSONSerialization.data(withJSONObject: metadata, options: [.prettyPrinted, .sortedKeys]).write(to: directory.appendingPathComponent("transcript.json"), options: .atomic)
            } catch { try? FileManager.default.removeItem(at: directory); throw error }
            message = "Saved in Files → On My iPhone → Lipflow → Evaluation."
        } catch { message = error.localizedDescription }
    }
    let camera = Camera(), model = ModelStore()
    private var recordingLimit: Task<Void, Never>?
    func prepare(autoRecord: Bool = false) {
        camera.status = { [weak self] value in Task { @MainActor in self?.message = value } }
        camera.limitReached = { Task { @MainActor in self.stop() } }
        camera.start { ok in Task { @MainActor in self.ready = ok; self.updateMotion(); if ok && autoRecord { self.begin() } } }
    }
    func begin() {
        guard ready, !busy, !recording else { return }
        lastClip = nil; recording = true; message = "Mouth naturally. Tap Stop when finished."; camera.begin()
        recordingLimit?.cancel()
        recordingLimit = Task {
            try? await Task.sleep(for: .seconds(10))
            if !Task.isCancelled { stop() }
        }
    }
    func stop() {
        guard recording else { return }
        recordingLimit?.cancel(); recording = false; busy = true; message = "Reading your lips…"
        camera.finish { result in
            Task {
                do {
                    let (crops,count) = try result.get()
                    self.lastClip = (crops, count)
                    let result = try await self.model.infer(crops: crops, count: count)
                    self.text = result
                    if !result.isEmpty { UIPasteboard.general.string = result }
                    self.message = result.isEmpty ? "No words recognized. Try again in brighter light." : "Copied. Switch apps and paste."
                } catch { self.message = error.localizedDescription }
                self.busy = false
            }
        }
    }
    func sample() {
        guard !busy && !recording else { return }
        busy = true; message = "Reading bundled public sample…"
        Task {
            do {
                let data = try Data(contentsOf: Bundle.main.url(forResource: "sample", withExtension: "roi")!)
                let result = try await model.infer(crops: data, count: data.count / (96*96))
                text = result; UIPasteboard.general.string = result
                message = "Public sample decoded on device and copied."
            } catch { message = error.localizedDescription }
            busy = false
        }
    }
    func suspend() { motion.onCapture = nil; motion.stop(); recordingLimit?.cancel(); recording = false; ready = false; camera.cancel() }
    func startFromIntent() { prepare(autoRecord: true) }
}

struct MouthIntent: AppIntent {
    static var title: LocalizedStringResource = "Record with Lipflow"
    static var description = IntentDescription("Open Lipflow and start silent dictation. Tap Stop when finished, or recording ends after 10 seconds.")
    static var openAppWhenRun = true
    @MainActor func perform() async throws -> some IntentResult {
        Flow.shared.startFromIntent(); return .result()
    }
}
struct LipShortcuts: AppShortcutsProvider {
    static var appShortcuts: [AppShortcut] {
        AppShortcut(intent: MouthIntent(), phrases: ["Record with \(.applicationName)"], shortTitle: "Mouth words", systemImageName: "waveform")
    }
}
@main struct LipflowApp: App {
    var body: some Scene { WindowGroup { ContentView() } }
}
struct Preview: UIViewRepresentable {
    let session: AVCaptureSession
    final class Surface: UIView {
        override class var layerClass: AnyClass { AVCaptureVideoPreviewLayer.self }
    }
    func makeUIView(context: Context) -> Surface {
        let v = Surface(); let layer = v.layer as! AVCaptureVideoPreviewLayer
        layer.session = session; layer.videoGravity = .resizeAspectFill
        return v
    }
    func updateUIView(_ view: Surface, context: Context) {}
}
struct ContentView: View {
    @StateObject var flow = Flow.shared
    @Environment(\.scenePhase) var scene
    @State private var importing = false
    @State private var showSetup = false
    private let pink = Color(red: 1, green: 0.3, blue: 0.5)
    var body: some View {
        NavigationStack {
            ScrollView {
                VStack(alignment: .leading, spacing: 22) {
                    HStack { Label("SILENT DICTATION", systemImage: "lock.fill").font(.caption.weight(.semibold)); Spacer(); Text("ON DEVICE").font(.caption2.bold()).foregroundStyle(pink) }.foregroundStyle(.secondary)
                    Text("Your words.\nWithout a sound.").font(.system(size: 36, weight: .semibold, design: .rounded))
                    ZStack {
                        RoundedRectangle(cornerRadius: 28).fill(Color.white.opacity(0.06))
                        if flow.ready { Preview(session: flow.camera.session).clipShape(RoundedRectangle(cornerRadius: 28)) }
                        else { VStack(spacing: 14) { Image(systemName: "face.dashed").font(.system(size: 65, weight: .ultraLight)); Text("Face the front camera").font(.headline); Text("Good light · Phone at eye level").font(.caption).foregroundStyle(.secondary) } }
                        VStack { Spacer(); Text(flow.recording ? "● RECORDING · 10 SEC MAX" : "PRIVATE BY DESIGN").font(.caption2.bold()).padding(10).background(.ultraThinMaterial, in: Capsule()).padding() }
                    }.frame(height: 250)
                    Text(flow.message).font(.subheadline).foregroundStyle(.secondary).frame(minHeight: 40, alignment: .leading).accessibilityIdentifier("status")
                    Button(flow.recording ? "Stop recording" : "Record") {
                        if flow.recording { flow.stop() } else { flow.begin() }
                    }.font(.headline).frame(maxWidth: .infinity).padding(.vertical, 23)
                        .background(flow.recording ? Color.red : pink, in: Capsule()).foregroundStyle(.white)
                        .disabled(!flow.ready || flow.busy)
                    Button("Save clip + transcript for evaluation", action: flow.saveClip)
                        .disabled(flow.recording || flow.busy || !flow.hasClip)
                    if flow.busy { ProgressView().frame(maxWidth: .infinity) }
                    VStack(alignment: .leading, spacing: 10) {
                        HStack { Text("TRANSCRIPT").font(.caption.bold()); Spacer(); Button("Copy") { UIPasteboard.general.string = flow.text }.disabled(flow.text.isEmpty) }
                        TextEditor(text: $flow.text).frame(minHeight: 90).scrollContentBackground(.hidden).accessibilityIdentifier("transcript")
                    }.padding().background(Color.white.opacity(0.06), in: RoundedRectangle(cornerRadius: 20))
                    #if targetEnvironment(simulator)
                    Button("Decode bundled public sample") { flow.sample() }.disabled(flow.busy)
                    Text("Simulator has no front camera. Sample uses real, preprocessed video frames.").font(.caption).foregroundStyle(.secondary)
                    #endif
                    Text("Greedy CTC prototype · Review before pasting").font(.caption).foregroundStyle(.secondary)
                }.padding(24)
            }.background(Color(red: 0.065, green: 0.06, blue: 0.095))
            .navigationTitle("lipflow").navigationBarTitleDisplayMode(.inline)
            .toolbar { Button { showSetup = true } label: { Image(systemName: "slider.horizontal.3") }.accessibilityLabel("Calibration and model") }
            .sheet(isPresented: $showSetup) {
                NavigationStack {
                    Form {
                        Section("Calibrate your camera") { Text("Hold the phone at eye level, with your whole face visible. Use steady light and keep your head still. Mouth a short sentence, then check the transcript.") }
                        Section("Personalize on your Mac") {
                            Text("Train on your face using Lipflow on Mac. Export the trained weights with ios/tools/convert.py --personal, then import the resulting .mlpackage here. No training or uploads happen on this phone.")
                            Button("Import personalized model") { importing = true }
                            Button("Use stock model") { Task { do { try await flow.model.reset(); flow.personal = false; flow.message = "Stock model selected." } catch { flow.message = error.localizedDescription } } }
                        }
                        Section("Action Button & Shortcuts") { Text("Choose Shortcuts → Record with Lipflow. It opens this app and records for up to 10 seconds. Tap Stop to finish sooner. Camera permission is required on first use.") }
                        Section("Experimental AirPods motion") {
                            Toggle("Enable motion capture this session", isOn: $flow.experimentalMotion)
                                .onChange(of: flow.experimentalMotion) { _, _ in flow.updateMotion() }
                            Text("Off by default. Foreground only. Head turns, walking and chewing may trigger recording. This is not a speech detector.")
                        }
                        Section("Saved evaluation clips") { Text("Save after recording to keep the aligned grayscale mouth clip and your edited transcript locally. Copy or delete Evaluation folders in Files. Clips contain mouth images at 25 fps, not audio or full-face video.") }
                        Section("Text in other apps") { Text("Successful results copy automatically. Switch to another app and paste. iOS keyboard extensions cannot use the camera.") }
                    }.navigationTitle("Setup").toolbar { Button("Done") { showSetup = false } }
                }.presentationDetents([.large])
            }
            .fileImporter(isPresented: $importing, allowedContentTypes: [UTType(filenameExtension: "mlpackage") ?? .package]) { result in
                Task { do { let url = try result.get(); try await flow.model.importPersonal(url); flow.personal = true; flow.message = "Personalized model loaded." } catch { flow.message = error.localizedDescription } }
            }
            .task {
                flow.prepare()
                #if DEBUG
                if ProcessInfo.processInfo.arguments.contains("--setup") { showSetup = true }
                if ProcessInfo.processInfo.arguments.contains("--sample") { flow.sample() }
                #endif
            }
            .onChange(of: scene) { _, value in if value == .active { flow.prepare() } else if value == .background { flow.suspend() } }
        }.preferredColorScheme(.dark).tint(pink)
    }
}
