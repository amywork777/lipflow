// swift-tools-version:5.9
import PackageDescription

let package = Package(
    name: "LipflowKit",
    platforms: [.macOS(.v14), .iOS(.v17)],
    products: [
        .library(name: "LipflowKit", targets: ["LipflowKit"]),
        .executable(name: "lipflow-bench", targets: ["lipflow-bench"]),
        .executable(name: "lipflow-video-bench", targets: ["lipflow-video-bench"]),
    ],
    targets: [
        // Core/ is pure Swift (Foundation only) and builds and tests on Linux.
        // Apple/ is wrapped in #if canImport(CoreML) / canImport(Vision).
        .target(name: "LipflowKit", path: "Sources/LipflowKit"),
        // Benchmark of the Core ML pipeline against the Python app (macOS only).
        .executableTarget(name: "lipflow-bench", dependencies: ["LipflowKit"], path: "Sources/lipflow-bench"),
        // The same with Apple Vision landmarks read from the benchmark videos (macOS only).
        .executableTarget(name: "lipflow-video-bench", dependencies: ["LipflowKit"], path: "Sources/lipflow-video-bench"),
        .testTarget(
            name: "LipflowKitTests",
            dependencies: ["LipflowKit"],
            path: "Tests/LipflowKitTests",
            exclude: ["Fixtures"]  // read from the source tree via #filePath
        ),
    ]
)
