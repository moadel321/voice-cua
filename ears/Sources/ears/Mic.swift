import AVFoundation
import Foundation

// `ears --mic`: the microphone with macOS voice processing switched on, which takes out whatever
// this Mac is playing itself (a video, the `say` voice). Without it a playing video was heard as
// requests. Writes raw 16 kHz mono Int16 samples to stdout until stdout closes.
final class Mic: @unchecked Sendable {
    private let engine = AVAudioEngine()
    private let target = AVAudioFormat(commonFormat: .pcmFormatInt16, sampleRate: 16_000, channels: 1, interleaved: true)!
    private var converter: AVAudioConverter?

    func start() throws {
        let input = engine.inputNode
        try input.setVoiceProcessingEnabled(true)
        // Voice processing turns other audio down by default, as in a call. Keep the video at its volume.
        input.voiceProcessingOtherAudioDuckingConfiguration = .init(enableAdvancedDucking: false, duckingLevel: .min)
        let format = input.outputFormat(forBus: 0)
        guard format.sampleRate > 0, let converter = AVAudioConverter(from: format, to: target) else {
            throw NSError(domain: "ears", code: 1, userInfo: [NSLocalizedDescriptionKey: "no usable microphone format: \(format)"])
        }
        self.converter = converter
        input.installTap(onBus: 0, bufferSize: 1024, format: format) { [self] buffer, _ in write(buffer) }
        engine.prepare()
        try engine.start()
    }

    private func write(_ buffer: AVAudioPCMBuffer) {
        guard let converter else { return }
        let capacity = AVAudioFrameCount(Double(buffer.frameLength) * target.sampleRate / buffer.format.sampleRate) + 32
        guard let out = AVAudioPCMBuffer(pcmFormat: target, frameCapacity: capacity) else { return }
        var given = false
        var failure: NSError?
        converter.convert(to: out, error: &failure) { _, status in
            if given {
                status.pointee = .noDataNow
                return nil
            }
            given = true
            status.pointee = .haveData
            return buffer
        }
        guard failure == nil, out.frameLength > 0, let samples = out.int16ChannelData else { return }
        FileHandle.standardOutput.write(Data(bytes: samples[0], count: Int(out.frameLength) * MemoryLayout<Int16>.size))
    }
}
