// swift-tools-version: 6.0
import PackageDescription

// The "ears" helper: loads the Parakeet Unified CoreML model that VoiceInk/FluidAudio already
// keeps in ~/Library/Application Support/FluidAudio/Models and transcribes utterances for the
// Python app. It never downloads a model.
let package = Package(
    name: "ears",
    platforms: [.macOS(.v14)],
    dependencies: [
        .package(url: "https://github.com/FluidInference/FluidAudio.git", exact: "0.15.7")
    ],
    targets: [
        .executableTarget(
            name: "ears",
            dependencies: [.product(name: "FluidAudio", package: "FluidAudio")]
        )
    ]
)
