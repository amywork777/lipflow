import AVFoundation
import CoreGraphics
import CoreMedia
import CoreVideo
import LipflowAppCore
import LipflowKit

struct CameraInfo: Identifiable, Hashable {
    let id: String    // AVCaptureDevice.uniqueID
    let name: String
}

/// What the HUD shows while you dictate.
struct MouthFrame {
    let image: CGImage?
    /// Lip contour in image pixels (MouthThumbnail.width × .height), mirrored like the image.
    let lips: [CGPoint]
    let hasFace: Bool
    /// Lip-motion meter, 0…1.
    let level: Double
}

@MainActor
protocol CameraDelegate: AnyObject {
    func camera(_ camera: Camera, didProduce frame: MouthFrame)
    func cameraRecordingTooLong(_ camera: Camera)
}

/// One dictation's frames: LipflowKit's Clip (thread-safe) plus what the camera queue tracks.
final class Recording: @unchecked Sendable {
    let clip = Clip()
    /// When the key went down (system uptime): the log's "first frame … after the key".
    let startedAt = ProcessInfo.processInfo.systemUptime

    // Camera queue only:
    /// The last face box, reused for frames where the face is lost or not tracked (as in Python's
    /// face_crop).
    var faceBox: FaceBox?
    var tooLongReported = false
    /// Vision's time and number of tracked frames in this recording (the camera queue adds, the
    /// final read logs it).
    let vision = Locked((seconds: 0.0, frames: 0))

    // Model queue only:
    /// The mouth crops so far, shared by the live previews and the final read so each only
    /// computes the frames that arrived since the last one (`read_recording` in the Python app).
    var crops = IncrementalCrops()

    /// The clip's mouth crops so far (`MouthCrops.make` on it, exactly), or nil without a face.
    /// Model queue only.
    func mouthCrops() -> [UInt8]? {
        let snapshot = clip.snapshot()
        return crops.update(times: snapshot.times, frames: snapshot.frames, anchors: snapshot.anchors)
    }

    var frameCount: Int { clip.count }
    var duration: Double { clip.duration }
    var faceRatio: Double { clip.faceRatio }
    var mouthOpen: [Double] { clip.mouthOpenness }
}

/// The webcam, port of `lipflow/camera.py`: opened lazily on the first recording, warm-up frames
/// skipped, closed again after 45 s without a recording so the green light isn't on all day.
/// While recording, every frame is kept as a grayscale copy of the face region and goes through
/// Vision face tracking (every 2nd or 3rd frame when Vision is slower than the camera, see
/// FaceTrackingThrottle), so letting go of the key leaves only the model to run.
final class Camera: NSObject, AVCaptureVideoDataOutputSampleBufferDelegate, @unchecked Sendable {
    static let idleClose: TimeInterval = 45
    static let warmupFrames = 3  // the first frames are often black while exposure settles
    static let thumbnailInterval = 1.0 / 15

    /// Read and written on the main thread only.
    weak var delegate: (any CameraDelegate)?

    private struct State {
        var recording: Recording?
        var output: ObjectIdentifier?
        var ready = false
        var error: String?
        var lastUsed = Date()
    }
    private let state = Locked(State())
    private let uiBusy = Locked(false)  // a HUD frame is waiting on the main thread

    private let sessionQueue = DispatchQueue(label: "com.lipflow.camera.session")
    private let videoQueue = DispatchQueue(label: "com.lipflow.camera.video", qos: .userInteractive)
    private var session: AVCaptureSession?      // session queue only
    private var warmFrames = 0                  // video queue only
    private var tracker: FaceTracker?           // video queue only
    private var throttle = FaceTrackingThrottle()  // video queue only
    private var lastFace: FaceTracker.Observation?  // video queue only: the last tracked frame's, for the HUD
    private var lastThumbnailTime = -Double.infinity  // video queue only

    // MARK: recording (any thread)

    var recording: Recording? { state.get().recording }
    var isReady: Bool { state.get().ready }
    var error: String? { state.get().error }

    func startRecording() -> Recording {
        let recording = Recording()
        state.mutate { s in
            s.recording = recording
            s.error = nil
            s.lastUsed = Date()
        }
        sessionQueue.async {
            guard self.state.get().recording === recording, self.session == nil else { return }
            self.openSession()
        }
        return recording
    }

    func stopRecording() -> Recording? {
        let recording = state.mutate { s -> Recording? in
            let recording = s.recording
            s.recording = nil
            s.lastUsed = Date()
            return recording
        }
        if let recording, recording.frameCount == 0 { close() }
        return recording
    }

    // MARK: lifecycle

    func restartIfStalled(_ recording: Recording) {
        sessionQueue.async {
            let retire = self.state.mutate { state in
                guard state.recording === recording, recording.frameCount == 0 else { return false }
                state.output = nil
                state.ready = false
                return true
            }
            guard retire else { return }
            self.closeSession()
            guard self.state.get().recording === recording else { return }
            self.openSession()
        }
    }

    func close() {
        sessionQueue.async { self.closeSession() }
    }

    private func closeSession() {
        state.mutate {
            $0.output = nil
            $0.ready = false
            $0.error = nil
        }
        guard let session else { return }
        for case let output as AVCaptureVideoDataOutput in session.outputs {
            output.setSampleBufferDelegate(nil, queue: nil)
        }
        session.stopRunning()
        self.session = nil
        Log.camera.info("camera closed")
    }

    /// A different camera was picked in Settings: takes effect on the next recording.
    func sourceChanged() {
        close()
    }

    // MARK: devices

    static func devices() -> [AVCaptureDevice] {
        AVCaptureDevice.DiscoverySession(deviceTypes: [.builtInWideAngleCamera, .external, .continuityCamera],
                                         mediaType: .video, position: .unspecified).devices
    }

    static func list() -> [CameraInfo] {
        devices().map { CameraInfo(id: $0.uniqueID, name: $0.localizedName) }
    }

    static func isPhone(_ device: AVCaptureDevice) -> Bool {
        device.deviceType == .continuityCamera || device.localizedName.lowercased().contains("iphone")
    }

    /// "auto" → the Mac's own camera, never an iPhone unless it is the only one.
    static func pick(_ preference: String) -> AVCaptureDevice? {
        let all = devices()
        if preference != "auto", let chosen = all.first(where: { $0.uniqueID == preference }) {
            return chosen
        }
        if let builtIn = all.first(where: { $0.deviceType == .builtInWideAngleCamera }) {
            return builtIn
        }
        return all.first(where: { !isPhone($0) }) ?? all.first ?? AVCaptureDevice.default(for: .video)
    }

    // MARK: session (session queue)

    private func openSession() {
        state.mutate { $0.error = nil }
        guard let device = Camera.pick(Prefs.cameraID) else {
            fail("No camera found")
            return
        }
        do {
            let input = try AVCaptureDeviceInput(device: device)
            let session = AVCaptureSession()
            session.beginConfiguration()
            if session.canSetSessionPreset(.hd1280x720) {
                session.sessionPreset = .hd1280x720
            }
            guard session.canAddInput(input) else {
                session.commitConfiguration()
                fail("Couldn't use \(device.localizedName)")
                return
            }
            session.addInput(input)
            let output = AVCaptureVideoDataOutput()
            output.videoSettings = [kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA]
            // A frame that comes while the last one is still being handled (a slow Vision call)
            // waits instead of being dropped: a dropped frame comes back as a repeat at 25 fps.
            // FaceTrackingThrottle keeps the backlog short (late frames skip Vision until it
            // drains), so this doesn't pile up frames or memory.
            output.alwaysDiscardsLateVideoFrames = false
            output.setSampleBufferDelegate(self, queue: videoQueue)
            guard session.canAddOutput(output) else {
                session.commitConfiguration()
                fail("Couldn't read frames from \(device.localizedName)")
                return
            }
            session.addOutput(output)
            // Unmirrored frames: the subject's right eye on the image left, as the model expects.
            if let connection = output.connection(with: .video), connection.isVideoMirroringSupported {
                connection.automaticallyAdjustsVideoMirroring = false
                connection.isVideoMirrored = false
            }
            session.commitConfiguration()
            Camera.prefer30fps(device)
            videoQueue.async {
                self.warmFrames = 0
                self.lastThumbnailTime = -Double.infinity
                self.throttle = FaceTrackingThrottle()
                self.lastFace = nil
            }
            state.mutate { $0.output = ObjectIdentifier(output) }
            self.session = session
            session.startRunning()
            Log.camera.info("camera open: \(device.localizedName, privacy: .public)")
        } catch {
            fail("Couldn't open the camera. Allow Lipflow in System Settings → Privacy & Security → Camera")
            Log.camera.error("open: \(describe(error), privacy: .public)")
        }
    }

    private func fail(_ message: String) {
        Log.camera.error("\(message, privacy: .public)")
        state.mutate { s in
            s.error = message
        }
    }

    /// Lip reading wants 25+ fps; don't let auto exposure drop the rate in a dim room.
    private static func prefer30fps(_ device: AVCaptureDevice) {
        let supports30 = device.activeFormat.videoSupportedFrameRateRanges.contains {
            $0.minFrameRate <= 30 && 30 <= $0.maxFrameRate
        }
        guard supports30 else { return }
        do {
            try device.lockForConfiguration()
            device.activeVideoMinFrameDuration = CMTime(value: 1, timescale: 30)
            device.activeVideoMaxFrameDuration = CMTime(value: 1, timescale: 30)
            device.unlockForConfiguration()
        } catch {
            Log.camera.info("couldn't fix the frame rate: \(error.localizedDescription, privacy: .public)")
        }
    }

    // MARK: frames (video queue)

    func captureOutput(_ output: AVCaptureOutput, didOutput sampleBuffer: CMSampleBuffer,
                       from connection: AVCaptureConnection) {
        let outputID = ObjectIdentifier(output)
        guard let pixelBuffer = CMSampleBufferGetImageBuffer(sampleBuffer) else { return }
        let current = state.get()
        guard current.output == outputID else { return }
        warmFrames += 1
        if warmFrames == Camera.warmupFrames {
            state.mutate {
                if $0.output == outputID { $0.ready = true }
            }
        }
        guard let recording = current.recording else {
            if Date().timeIntervalSince(current.lastUsed) > Camera.idleClose {
                sessionQueue.async {
                    let latest = self.state.get()
                    guard latest.output == outputID, latest.recording == nil,
                          Date().timeIntervalSince(latest.lastUsed) > Camera.idleClose else { return }
                    self.closeSession()
                }
            }
            return
        }
        guard warmFrames >= Camera.warmupFrames else { return }
        let time = CMTimeGetSeconds(CMSampleBufferGetPresentationTimeStamp(sampleBuffer))
        process(pixelBuffer, time: time, into: recording, outputID: outputID)
    }

    private func process(_ pixelBuffer: CVPixelBuffer, time: Double, into recording: Recording,
                         outputID: ObjectIdentifier) {
        let arrived = Camera.hostTime()
        if recording.frameCount == 0 {
            throttle.newRecording()
            // Words mouthed before this frame are lost: long when the camera was closed (idle).
            let wait = ProcessInfo.processInfo.systemUptime - recording.startedAt
            Log.camera.info("first frame \(wait, format: .fixed(precision: 2), privacy: .public) s after the key")
        }
        // Vision on every frame while it keeps up with the camera, else on every 2nd or 3rd. The
        // frames in between keep their own pixels; MouthCrops interpolates their anchors, and
        // they don't count as frames without a face.
        let tracked = throttle.shouldTrack(time: time, now: arrived)
        var face: FaceTracker.Observation?
        var trackingSeconds: Double?
        if tracked {
            if tracker == nil { tracker = FaceTracker() }
            face = tracker?.detect(pixelBuffer)
            trackingSeconds = Camera.hostTime() - arrived
            if let trackingSeconds { recording.vision.mutate { $0.seconds += trackingSeconds; $0.frames += 1 } }
            lastFace = face
        }
        defer {
            let total = Camera.hostTime() - arrived
            throttle.record(tracking: trackingSeconds, other: total - (trackingSeconds ?? 0))
        }

        // Keep only the face (1.5 × the landmarks' box) at full resolution, plus its offset:
        // 720p detail without ~1 GB a minute of full frames. Gray as OpenCV's BGR2GRAY, bit-exact.
        // Untracked frames reuse the last box.
        if let face { recording.faceBox = face.faceBox }
        guard let gray = GrayFrame(pixelBuffer: pixelBuffer, box: recording.faceBox) else { return }
        let appended = state.mutate { current in
            guard current.output == outputID, current.recording === recording else { return false }
            recording.clip.append(time: time, frame: gray, anchors: face?.anchors, mouthOpen: face?.mouthOpen ?? 0,
                                  tracked: tracked)
            return true
        }
        guard appended else { return }

        if recording.duration > ClipCheck.maxSeconds, !recording.tooLongReported {
            recording.tooLongReported = true
            DispatchQueue.main.async { [weak self] in
                guard let self else { return }
                MainActor.assumeIsolated {
                    guard self.recording === recording else { return }
                    self.delegate?.cameraRecordingTooLong(self)
                }
            }
        }

        // The HUD's mouth view, at most 15 fps and never more than one frame waiting on the main
        // thread: queuing every frame let the backlog delay the key handling in the Python app.
        // Untracked frames show the lips of the last tracked one (a frame or two earlier).
        guard time - lastThumbnailTime >= Camera.thumbnailInterval - 0.005, !uiBusy.get() else { return }
        lastThumbnailTime = time
        let shown = tracked ? face : lastFace
        guard let frame = Camera.mouthFrame(pixelBuffer, lips: shown?.lips, mouthOpen: shown?.mouthOpen) else { return }
        uiBusy.set(true)
        DispatchQueue.main.async { [weak self] in
            guard let self else { return }
            defer { self.uiBusy.set(false) }
            MainActor.assumeIsolated {
                guard self.recording === recording else { return }
                self.delegate?.camera(self, didProduce: frame)
            }
        }
    }

    /// Now on the host clock, which capture timestamps use (FaceTrackingThrottle only compares
    /// the two up to a constant offset).
    private static func hostTime() -> Double {
        CMTimeGetSeconds(CMClockGetTime(CMClockGetHostTimeClock()))
    }

    private static func mouthFrame(_ pixelBuffer: CVPixelBuffer, lips: [SIMD2<Double>]?, mouthOpen: Double?) -> MouthFrame? {
        CVPixelBufferLockBaseAddress(pixelBuffer, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(pixelBuffer, .readOnly) }
        guard CVPixelBufferGetPixelFormatType(pixelBuffer) == kCVPixelFormatType_32BGRA,
              let address = CVPixelBufferGetBaseAddress(pixelBuffer) else { return nil }
        let thumbnail = MouthThumbnail.render(bgra: UnsafeRawPointer(address),
                                              bytesPerRow: CVPixelBufferGetBytesPerRow(pixelBuffer),
                                              width: CVPixelBufferGetWidth(pixelBuffer),
                                              height: CVPixelBufferGetHeight(pixelBuffer),
                                              lips: lips)
        return MouthFrame(image: image(from: thumbnail),
                          lips: thumbnail.lips.map { CGPoint(x: $0.x, y: $0.y) },
                          hasFace: thumbnail.hasFace,
                          level: min(1, max(0, (mouthOpen ?? 0) * 2.6)))
    }

    private static func image(from thumbnail: MouthThumbnail) -> CGImage? {
        guard let provider = CGDataProvider(data: Data(thumbnail.bgra) as CFData),
              let space = CGColorSpace(name: CGColorSpace.sRGB) else { return nil }
        // BGRA in memory = 32-bit little-endian ARGB with the alpha byte ignored.
        let info = CGBitmapInfo(rawValue: CGImageAlphaInfo.noneSkipFirst.rawValue | CGBitmapInfo.byteOrder32Little.rawValue)
        return CGImage(width: MouthThumbnail.width, height: MouthThumbnail.height, bitsPerComponent: 8,
                       bitsPerPixel: 32, bytesPerRow: MouthThumbnail.width * 4, space: space, bitmapInfo: info,
                       provider: provider, decode: nil, shouldInterpolate: true, intent: .defaultIntent)
    }
}
