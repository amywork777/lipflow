import AVFoundation
import MediaPipeTasksVision

/// All capture state and Vision work live on one serial queue. Frames stay in memory here; Flow can explicitly save aligned mouth crops.
final class Camera: NSObject, AVCaptureVideoDataOutputSampleBufferDelegate {
    let session = AVCaptureSession()
    let queue = DispatchQueue(label: "lipflow.camera")
    var status: ((String) -> Void)?
    var limitReached: (() -> Void)?
    private var tracker: FaceLandmarker?
    private var frames: [Data] = [], anchors: [[NSNumber]] = [], times: [Double] = []
    private var recording = false, configured = false
    private var width: Int32 = 0, height: Int32 = 0, lastStamp = -1
    static let groups = [
        [7,33,133,144,145,153,154,155,157,158,159,160,161,163,173,246],
        [249,263,362,373,374,380,381,382,384,385,386,387,388,390,398,466],
        [97,98,2,326,327],
        [0,13,14,17,37,39,40,61,78,80,81,82,84,87,88,91,95,146,178,181,185,191,267,269,270,291,308,310,311,312,314,317,318,321,324,375,402,405,409,415]
    ]
    func start(completion: @escaping (Bool) -> Void) {
        AVCaptureDevice.requestAccess(for: .video) { granted in
            guard granted else { self.status?("Camera access is off. Enable Lipflow in Settings → Privacy → Camera."); completion(false); return }
            self.queue.async {
                do {
                    if !self.configured {
                        guard let device = AVCaptureDevice.default(.builtInWideAngleCamera, for: .video, position: .front) else {
                            throw NSError(domain: "Camera", code: 1, userInfo: [NSLocalizedDescriptionKey: "No front camera. Simulator supports UI and sample inference only."])
                        }
                        let options = FaceLandmarkerOptions()
                        options.baseOptions.modelAssetPath = Bundle.main.path(forResource: "face_landmarker", ofType: "task") ?? ""
                        options.runningMode = .video; options.numFaces = 1
                        self.tracker = try FaceLandmarker(options: options)
                        self.session.beginConfiguration()
                        self.session.sessionPreset = .vga640x480
                        let input = try AVCaptureDeviceInput(device: device)
                        guard self.session.canAddInput(input) else { self.session.commitConfiguration(); completion(false); return }
                        self.session.addInput(input)
                        let output = AVCaptureVideoDataOutput()
                        output.videoSettings = [kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA]
                        output.alwaysDiscardsLateVideoFrames = true
                        output.setSampleBufferDelegate(self, queue: self.queue)
                        guard self.session.canAddOutput(output) else { self.session.commitConfiguration(); completion(false); return }
                        self.session.addOutput(output)
                        if let connection = output.connection(with: .video) {
                            if connection.isVideoRotationAngleSupported(90) { connection.videoRotationAngle = 90 }
                            connection.automaticallyAdjustsVideoMirroring = false
                            connection.isVideoMirrored = false
                        }
                        self.session.commitConfiguration(); self.configured = true
                    }
                    self.session.startRunning(); completion(true)
                } catch { self.status?(error.localizedDescription); completion(false) }
            }
        }
    }
    func begin() { queue.async { self.frames = []; self.anchors = []; self.times = []; self.recording = true } }
    func cancel() { queue.async { self.recording = false; self.frames = []; self.anchors = []; self.times = []; self.session.stopRunning() } }
    func finish(completion: @escaping (Result<(Data,Int),Error>) -> Void) {
        queue.async {
            self.recording = false
            defer { self.frames = []; self.anchors = []; self.times = [] }
            let idx = LipDecode.indices(self.times)
            guard idx.count >= 10, idx.count <= 250,
                  let url = Bundle.main.url(forResource: "reference", withExtension: "json"),
                  let data = try? Data(contentsOf: url), let ref = try? JSONDecoder().decode([Double].self, from: data),
                  let crops = ROI.crops(idx.map { self.frames[$0] }, width: self.width, height: self.height, anchors: idx.map { self.anchors[$0] }, reference: ref.map { NSNumber(value: $0) }) else {
                completion(.failure(NSError(domain: "Lipflow", code: 2, userInfo: [NSLocalizedDescriptionKey: "No usable clip. Face the camera and mouth for at least half a second."]))); return
            }
            completion(.success((crops,idx.count)))
        }
    }
    func captureOutput(_ output: AVCaptureOutput, didOutput sampleBuffer: CMSampleBuffer, from connection: AVCaptureConnection) {
        guard recording, let buffer = CMSampleBufferGetImageBuffer(sampleBuffer) else { return }
        let time = CMSampleBufferGetPresentationTimeStamp(sampleBuffer).seconds
        if let first = times.first, time-first >= 9.96 { recording = false; limitReached?(); return }
        do {
            let stamp = max(lastStamp+1, Int(time*1000)); lastStamp = stamp
            let result = try tracker?.detect(videoFrame: MPImage(pixelBuffer: buffer), timestampInMilliseconds: stamp)
            width = Int32(CVPixelBufferGetWidth(buffer)); height = Int32(CVPixelBufferGetHeight(buffer))
            var points: [NSNumber] = []
            if let face = result?.faceLandmarks.first {
                for group in Self.groups {
                    let x = group.reduce(Float(0)) { $0 + face[$1].x } / Float(group.count)
                    let y = group.reduce(Float(0)) { $0 + face[$1].y } / Float(group.count)
                    points += [NSNumber(value: x * Float(width)), NSNumber(value: y * Float(height))]
                }
            }
            frames.append(ROI.gray(buffer)); anchors.append(points); times.append(time)
        } catch { status?(error.localizedDescription) }
    }
}
