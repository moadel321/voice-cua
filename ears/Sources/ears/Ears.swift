import FluidAudio
import Foundation

// Protocol, one request at a time:
//   stdin : "<sample count>\n" followed by that many little-endian Float32 samples (16 kHz mono)
//   stdout: one line per reply, prefixed with "@@" so library log lines can never be mistaken for it
//           @@{"ready":true,"load_ms":812}
//           @@{"text":"Close this window.","ms":24.1}
//           @@{"error":"..."}

@main
struct Ears {
    static func reply(_ fields: [String: Any]) {
        let data = (try? JSONSerialization.data(withJSONObject: fields)) ?? Data("{}".utf8)
        FileHandle.standardOutput.write(Data("@@".utf8) + data + Data("\n".utf8))
    }

    /// Reads exactly `count` bytes, or returns nil when stdin closes.
    static func read(_ count: Int) -> Data? {
        var data = Data()
        while data.count < count {
            guard let chunk = try? FileHandle.standardInput.read(upToCount: count - data.count), !chunk.isEmpty
            else { return nil }
            data.append(chunk)
        }
        return data
    }

    static func readLine() -> String? {
        var bytes = Data()
        while true {
            guard let byte = read(1) else { return nil }
            if byte[0] == 0x0A { return String(decoding: bytes, as: UTF8.self) }
            bytes.append(byte)
        }
    }

    static func main() async {
        if CommandLine.arguments.contains("--mic") {
            let mic = Mic()
            do { try mic.start() } catch {
                FileHandle.standardError.write(Data("mic: \(error.localizedDescription)\n".utf8))
                exit(1)
            }
            while true { try? await Task.sleep(nanoseconds: 1_000_000_000) }
        }
        let folder =
            CommandLine.arguments.count > 1
            ? URL(fileURLWithPath: CommandLine.arguments[1])
            : FileManager.default.homeDirectoryForCurrentUser
                .appendingPathComponent("Library/Application Support/FluidAudio/Models/parakeet-unified-en-0.6b")
        let manager = UnifiedAsrManager()
        let started = Date()
        do {
            try await manager.loadModels(from: folder)
            _ = try await manager.transcribe([Float](repeating: 0, count: 16_000))  // first run compiles for the Neural Engine
        } catch {
            reply(["error": "could not load \(folder.path): \(error)"])
            exit(1)
        }
        reply(["ready": true, "load_ms": Int(Date().timeIntervalSince(started) * 1000)])

        while let header = readLine() {
            guard let count = Int(header.trimmingCharacters(in: .whitespaces)), count > 0,
                let raw = read(count * MemoryLayout<Float>.size)
            else { break }
            let samples = raw.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
            let begin = Date()
            do {
                let text = try await manager.transcribe(samples)
                reply(["text": text, "ms": (Date().timeIntervalSince(begin) * 10_000).rounded() / 10])
            } catch {
                reply(["error": "\(error)"])
            }
        }
    }
}
