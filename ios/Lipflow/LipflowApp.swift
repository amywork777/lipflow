import SwiftUI
import AVFoundation
import AppIntents
import UniformTypeIdentifiers

@MainActor final class Flow: ObservableObject {
    static let shared = Flow()
    @Published var recording = false
    @Published var busy = false
    @Published var message = "Hold, mouth your words, release."
    @Published var text = ""
    @Published var ready = false
    @Published var personal = false
    let camera = Camera(), model = ModelStore()
    private var recordingLimit: Task<Void, Never>?
    func prepare(autoRecord: Bool = false) {
        camera.status = { [weak self] value in Task { @MainActor in self?.message = value } }
        camera.limitReached = { Task { @MainActor in self.stop() } }
        camera.start { ok in Task { @MainActor in self.ready = ok; if ok && autoRecord { self.begin() } } }
    }
    func begin() {
        guard ready, !busy, !recording else { return }
        recording = true; message = "Mouth naturally. Release when finished."; camera.begin()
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
    func suspend() { recordingLimit?.cancel(); recording = false; ready = false; camera.cancel() }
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
                    Text(flow.recording ? "Release to finish" : "Hold to mouth")
                        .font(.headline).frame(maxWidth: .infinity).padding(.vertical, 23)
                        .background(flow.recording ? Color.red : pink, in: Capsule()).foregroundStyle(.white)
                        .contentShape(Capsule())
                        .gesture(DragGesture(minimumDistance: 0).onChanged { _ in flow.begin() }.onEnded { _ in flow.stop() })
                        .accessibilityAddTraits(.isButton)
                        .accessibilityAction { if flow.recording { flow.stop() } else { flow.begin() } }
                        .opacity(flow.ready && !flow.busy ? 1 : 0.5)
                    if flow.recording { Button("Stop recording", action: flow.stop).frame(maxWidth: .infinity) }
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
