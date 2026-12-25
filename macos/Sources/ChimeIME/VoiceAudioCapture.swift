import AVFoundation
import CChimeFFI
import Foundation
import os

/// Extracts mono `f32` PCM from any hardware audio format (1..N channels, float32/int16/int32,
/// interleaved or planar) and resamples cleanly to `16 kHz` with boxcar anti-aliasing.
///
/// Avoids `AVAudioConverter` channel-layout pitfalls on multi-channel USB/Studio Display mics and
/// Bluetooth HFP sample-rate switches.
public enum VoiceAudioResampler {
    /// Downmixes and resamples `samples` (mono `f32` at `sourceRate`) to `targetRate`.
    public static func resampleMono(
        _ mono: [Float],
        sourceRate: Double,
        targetRate: Double = 16_000
    ) -> [Float] {
        guard !mono.isEmpty, sourceRate.isFinite, sourceRate > 0, targetRate.isFinite, targetRate > 0 else {
            return []
        }
        if abs(sourceRate - targetRate) < 1.0 {
            return mono
        }
        let ratio = sourceRate / targetRate
        let outCount = Int((Double(mono.count) / ratio).rounded(.down))
        guard outCount > 0 else { return [] }

        var out = [Float]()
        out.reserveCapacity(outCount)
        if ratio > 1.25 {
            // Boxcar anti-aliased decimation (e.g. 48 kHz -> 16 kHz averages 3 source samples).
            for i in 0..<outCount {
                let start = Int(floor(Double(i) * ratio))
                let end = min(mono.count, max(start + 1, Int(ceil(Double(i + 1) * ratio))))
                var sum: Float = 0
                for j in start..<end {
                    sum += mono[j]
                }
                out.append(sum / Float(end - start))
            }
        } else {
            let maxIdx = mono.count - 1
            for i in 0..<outCount {
                let pos = Double(i) * ratio
                let idx = min(maxIdx, Int(pos))
                let next = min(maxIdx, idx + 1)
                let frac = Float(pos - Double(idx))
                out.append(mono[idx] * (1 - frac) + mono[next] * frac)
            }
        }
        return out
    }

    static func extractMonoFloat(_ buffer: AVAudioPCMBuffer) -> [Float] {
        let frames = Int(buffer.frameLength)
        let channels = Int(buffer.format.channelCount)
        guard frames > 0, channels > 0 else { return [] }

        var mono = [Float](repeating: 0, count: frames)
        let invCh = 1.0 / Float(channels)
        let interleaved = buffer.format.isInterleaved

        if let floatData = buffer.floatChannelData {
            if interleaved {
                let ptr = floatData[0]
                for i in 0..<frames {
                    var acc: Float = 0
                    let base = i * channels
                    for c in 0..<channels {
                        acc += ptr[base + c]
                    }
                    mono[i] = acc * invCh
                }
            } else {
                for c in 0..<channels {
                    let ch = floatData[c]
                    for i in 0..<frames {
                        mono[i] += ch[i] * invCh
                    }
                }
            }
            return mono
        }

        if let i16Data = buffer.int16ChannelData {
            let scale = invCh / 32768.0
            if interleaved {
                let ptr = i16Data[0]
                for i in 0..<frames {
                    var acc: Float = 0
                    let base = i * channels
                    for c in 0..<channels {
                        acc += Float(ptr[base + c])
                    }
                    mono[i] = acc * scale
                }
            } else {
                for c in 0..<channels {
                    let ch = i16Data[c]
                    for i in 0..<frames {
                        mono[i] += Float(ch[i]) * scale
                    }
                }
            }
            return mono
        }

        if let i32Data = buffer.int32ChannelData {
            let scale = invCh / 2_147_483_648.0
            if interleaved {
                let ptr = i32Data[0]
                for i in 0..<frames {
                    var acc: Float = 0
                    let base = i * channels
                    for c in 0..<channels {
                        acc += Float(ptr[base + c])
                    }
                    mono[i] = acc * scale
                }
            } else {
                for c in 0..<channels {
                    let ch = i32Data[c]
                    for i in 0..<frames {
                        mono[i] += Float(ch[i]) * scale
                    }
                }
            }
            return mono
        }

        return []
    }
}

/// Stateful `AVAudioConverter`-backed resampler preserving polyphase anti-aliasing filter state
/// across consecutive microphone buffers (`RFC-64` M3.4). Downmixes multi-channel hardware audio
/// to mono `Float32` first to avoid channel-layout pitfalls on USB / Studio Display mics.
internal final class StatefulMonoResampler {
    private var converter: AVAudioConverter?
    private var configuredRate: Double = 0
    private let targetFormat: AVAudioFormat

    init(targetRate: Double = 16_000) {
        self.targetFormat = AVAudioFormat(
            commonFormat: .pcmFormatFloat32,
            sampleRate: targetRate,
            channels: 1,
            interleaved: false
        )!
    }

    func resample(_ mono: [Float], sourceRate: Double) -> [Float] {
        guard !mono.isEmpty, sourceRate.isFinite, sourceRate > 0 else { return [] }
        let targetRate = targetFormat.sampleRate
        if abs(sourceRate - targetRate) < 1.0 {
            return mono
        }
        if converter == nil || abs(configuredRate - sourceRate) > 0.5 {
            guard let srcFmt = AVAudioFormat(
                commonFormat: .pcmFormatFloat32,
                sampleRate: sourceRate,
                channels: 1,
                interleaved: false
            ), let conv = AVAudioConverter(from: srcFmt, to: targetFormat) else {
                return VoiceAudioResampler.resampleMono(mono, sourceRate: sourceRate, targetRate: targetRate)
            }
            conv.sampleRateConverterQuality = AVAudioQuality.high.rawValue
            conv.primeMethod = .none
            self.converter = conv
            self.configuredRate = sourceRate
        }
        guard let conv = converter,
              let inBuf = AVAudioPCMBuffer(pcmFormat: conv.inputFormat, frameCapacity: AVAudioFrameCount(mono.count)),
              let inPtr = inBuf.floatChannelData?[0] else {
            return VoiceAudioResampler.resampleMono(mono, sourceRate: sourceRate, targetRate: targetRate)
        }
        inBuf.frameLength = AVAudioFrameCount(mono.count)
        mono.withUnsafeBufferPointer { src in
            if let base = src.baseAddress {
                inPtr.update(from: base, count: mono.count)
            }
        }
        let estFrames = max(16, Int(ceil(Double(mono.count) * (targetRate / sourceRate))) + 32)
        guard let outBuf = AVAudioPCMBuffer(pcmFormat: targetFormat, frameCapacity: AVAudioFrameCount(estFrames)) else {
            return VoiceAudioResampler.resampleMono(mono, sourceRate: sourceRate, targetRate: targetRate)
        }
        var consumed = false
        var convErr: NSError?
        let status = conv.convert(to: outBuf, error: &convErr) { _, outStatus in
            if consumed {
                outStatus.pointee = .noDataNow
                return nil
            }
            consumed = true
            outStatus.pointee = .haveData
            return inBuf
        }
        if status == .error || convErr != nil || outBuf.frameLength == 0 {
            return VoiceAudioResampler.resampleMono(mono, sourceRate: sourceRate, targetRate: targetRate)
        }
        guard let outPtr = outBuf.floatChannelData?[0] else { return [] }
        return Array(UnsafeBufferPointer(start: outPtr, count: Int(outBuf.frameLength)))
    }

    func reset() {
        converter?.reset()
    }
}

/// Resamples realtime microphone buffers to `16 kHz` mono `f32` and either buffers pre-roll audio
/// during hold-to-talk arming (`t = 0 ms`) or streams directly to Rust without blocking.
internal final class VoicePCMSink: @unchecked Sendable {
    private static let maxPreRollSamples = 16_000 // 1.0 s safety cap
    private let lock = NSLock()
    private var targetHandle: OpaquePointer?
    private var preRoll: [Float] = []
    private var receivedFrameCount: UInt64 = 0
    private let resampler = StatefulMonoResampler(targetRate: ChimeVoiceController.sampleRate)

    init(handle: OpaquePointer?) {
        self.targetHandle = handle
        if handle == nil {
            self.preRoll.reserveCapacity(4_096)
        }
    }

    var hasReceivedAudio: Bool {
        lock.lock()
        defer { lock.unlock() }
        return receivedFrameCount > 0
    }

    var currentTargetHandle: OpaquePointer? {
        lock.lock()
        defer { lock.unlock() }
        return targetHandle
    }

    func resetResampler() {
        lock.lock()
        defer { lock.unlock() }
        resampler.reset()
    }

    func consume(_ buffer: AVAudioPCMBuffer) {
        let rate = buffer.format.sampleRate
        guard rate.isFinite, rate > 0, buffer.frameLength > 0 else { return }
        let mono = VoiceAudioResampler.extractMonoFloat(buffer)
        guard !mono.isEmpty else { return }

        lock.lock()
        defer { lock.unlock() }
        receivedFrameCount &+= UInt64(mono.count)
        let resampled = resampler.resample(mono, sourceRate: rate)
        guard !resampled.isEmpty else { return }
        if let handle = targetHandle {
            Self.push(resampled, to: handle)
        } else {
            preRoll.append(contentsOf: resampled)
            if preRoll.count > Self.maxPreRollSamples {
                preRoll.removeFirst(preRoll.count - Self.maxPreRollSamples)
            }
        }
    }

    /// Promotes a pre-rolling sink into live streaming, flushing every sample captured since key-down
    /// in strict FIFO order so the first spoken syllable is never clipped.
    func promote(to handle: OpaquePointer) {
        lock.lock()
        defer { lock.unlock() }
        if !preRoll.isEmpty {
            Self.push(preRoll, to: handle)
            preRoll.removeAll(keepingCapacity: false)
        }
        targetHandle = handle
    }

    func invalidate() {
        lock.lock()
        defer { lock.unlock() }
        targetHandle = nil
        preRoll.removeAll(keepingCapacity: false)
    }

    private static func push(_ samples: [Float], to handle: OpaquePointer) {
        samples.withUnsafeBufferPointer { ptr in
            guard let base = ptr.baseAddress else { return }
            chime_voice_push_pcm(handle, base, ptr.count)
        }
    }

    nonisolated static func makeTapBlock(_ sink: VoicePCMSink) -> AVAudioNodeTapBlock {
        { buffer, _ in sink.consume(buffer) }
    }
}

internal enum VoiceCaptureError: LocalizedError {
    case noInputDevice
    case formatNotReady
    case objcException(String)

    var errorDescription: String? {
        switch self {
        case .noInputDevice: "没有可用的麦克风输入设备"
        case .formatNotReady: "麦克风音频格式切换中，未能完成初始化"
        case .objcException(let reason): reason
        }
    }
}

/// Owns a fresh `AVAudioEngine` per recording so AirPods / Bluetooth HFP headsets (e.g. Shokz) /
/// USB mic switches are picked up cleanly, with Objective-C `@try/@catch` guards and live
/// `.AVAudioEngineConfigurationChange` auto-recovery (GitHub #102).
///
/// All CoreAudio HAL spin-up (`AVAudioEngine.prepare()` / `start()` / `stop()`) runs on a
/// dedicated `.userInteractive` serial queue so pressing `Fn` never stalls `@MainActor` for
/// 300-650 ms before the HUD appears.
internal final class VoiceAudioCapture: @unchecked Sendable {
    private static let maxStartRetries = 3
    private static let retryDelayMs = 120
    private static let maxConfigRestarts = 4
    private static let zeroAudioWatchdogMs = 750

    private let audioQueue = DispatchQueue(label: "app.tyrchen.chime.voice.audio", qos: .userInteractive)
    private let stateLock = NSLock()
    private var generation: UInt64 = 0
    private var engine: AVAudioEngine?
    private var activeSink: VoicePCMSink?
    private var configObserver: NSObjectProtocol?
    private var configRestartCount = 0
    private var zeroAudioRecoveryAttempted = false

    /// Starts microphone capture asynchronously on hotkey-down into an in-memory pre-roll buffer so
    /// CoreAudio spin-up overlaps with the hold threshold with zero `@MainActor` stall.
    func startPreRoll() {
        let gen = nextGeneration()
        audioQueue.async { [self] in
            guard currentGeneration() == gen else { return }
            // Idempotent: only reuse an active pre-roll engine if it is genuinely running
            // (Bluetooth A2DP -> HFP negotiation can stop a pre-roll engine asynchronously).
            if let eng = engine, eng.isRunning, activeSink != nil {
                return
            }
            try? startEngineOnQueueWithRetry(handle: nil, gen: gen, reuseSink: nil)
        }
    }

    /// Promotes an active pre-roll capture seamlessly into live streaming (flushing buffered audio),
    /// or starts a fresh capture on `audioQueue` without blocking `@MainActor`.
    func promoteOrStart(
        handle: OpaquePointer,
        onError: @escaping @Sendable (String) -> Void
    ) {
        let gen = currentGeneration()
        let rawAddr = UInt(bitPattern: handle)
        audioQueue.async { [self] in
            guard currentGeneration() == gen else { return }
            guard let ptr = OpaquePointer(bitPattern: rawAddr) else { return }
            if let eng = engine, eng.isRunning, let sink = activeSink {
                sink.promote(to: ptr)
                scheduleZeroAudioWatchdog(gen: gen, expectedEngine: eng)
                return
            }
            // If a pre-roll sink buffered samples before CoreAudio halted the engine during a
            // Bluetooth HFP switch, promote and preserve that sink across the fresh engine start.
            let preservedSink = activeSink
            preservedSink?.promote(to: ptr)
            do {
                try startEngineOnQueueWithRetry(handle: ptr, gen: gen, reuseSink: preservedSink)
                if let eng = engine {
                    scheduleZeroAudioWatchdog(gen: gen, expectedEngine: eng)
                }
            } catch {
                onError(error.localizedDescription)
            }
        }
    }

    func stop() {
        _ = nextGeneration()
        audioQueue.async { [self] in
            stopOnQueue(preserveSink: false)
        }
    }

    private func nextGeneration() -> UInt64 {
        stateLock.lock()
        defer { stateLock.unlock() }
        generation &+= 1
        return generation
    }

    private func currentGeneration() -> UInt64 {
        stateLock.lock()
        defer { stateLock.unlock() }
        return generation
    }

    /// Retries transient CoreAudio / Bluetooth HFP negotiation failures (0 Hz bus format or HAL
    /// route reconfiguration during A2DP -> SCO handoff) before surfacing an error (GitHub #102).
    private func startEngineOnQueueWithRetry(
        handle: OpaquePointer?,
        gen: UInt64,
        reuseSink: VoicePCMSink?
    ) throws {
        var lastError: Error?
        for attempt in 0..<Self.maxStartRetries {
            guard currentGeneration() == gen else { return }
            do {
                try startEngineOnQueueOnce(handle: handle, gen: gen, reuseSink: reuseSink)
                return
            } catch {
                lastError = error
                if attempt + 1 < Self.maxStartRetries {
                    voiceLog.warning(
                        "AVAudioEngine start attempt \(attempt + 1, privacy: .public) failed (\(error.localizedDescription, privacy: .public)); retrying after BT/HAL settle"
                    )
                    Thread.sleep(forTimeInterval: Double(Self.retryDelayMs) / 1000.0)
                }
            }
        }
        if let lastError {
            throw lastError
        }
    }

    private func startEngineOnQueueOnce(
        handle: OpaquePointer?,
        gen: UInt64,
        reuseSink: VoicePCMSink?
    ) throws {
        stopOnQueue(preserveSink: reuseSink != nil)
        guard currentGeneration() == gen else { return }
        guard AVCaptureDevice.default(for: .audio) != nil else {
            throw VoiceCaptureError.noInputDevice
        }

        let engine = AVAudioEngine()
        let sink = reuseSink ?? VoicePCMSink(handle: handle)
        if reuseSink != nil {
            sink.resetResampler()
        }
        var startError: Error?
        var objcErr: NSError?

        let ok = chime_objc_try({
            let input = engine.inputNode
            let hwFormat = input.inputFormat(forBus: 0)
            let outFormat = input.outputFormat(forBus: 0)
            let activeFormat = (outFormat.sampleRate.isFinite && outFormat.sampleRate > 0 && outFormat.channelCount > 0)
                ? outFormat
                : hwFormat
            guard activeFormat.sampleRate.isFinite,
                  activeFormat.sampleRate > 0,
                  activeFormat.channelCount > 0 else {
                startError = VoiceCaptureError.formatNotReady
                return
            }
            // Prefer `format: nil` to adopt the live hardware output bus format, falling back to
            // an explicit Float32 PCM format matching `activeFormat` when an external Bluetooth/USB
            // device advertises `.otherFormat` (GitHub #102).
            let tapFormat: AVAudioFormat? = (activeFormat.commonFormat == .otherFormat)
                ? AVAudioFormat(
                    commonFormat: .pcmFormatFloat32,
                    sampleRate: activeFormat.sampleRate,
                    channels: activeFormat.channelCount,
                    interleaved: false
                )
                : nil
            input.installTap(onBus: 0, bufferSize: 1024, format: tapFormat, block: VoicePCMSink.makeTapBlock(sink))
            engine.prepare()
            do {
                try engine.start()
            } catch {
                input.removeTap(onBus: 0)
                startError = error
            }
        }, &objcErr)

        if !ok {
            let reason = objcErr?.localizedDescription ?? "音频输入初始化异常"
            _ = chime_objc_try({
                engine.stop()
                engine.inputNode.removeTap(onBus: 0)
            }, nil)
            throw VoiceCaptureError.objcException(reason)
        }
        if let startError {
            throw startError
        }
        if currentGeneration() != gen {
            if reuseSink == nil {
                sink.invalidate()
            }
            _ = chime_objc_try({
                engine.stop()
                engine.inputNode.removeTap(onBus: 0)
            }, nil)
            return
        }
        self.engine = engine
        self.activeSink = sink
        self.configObserver = NotificationCenter.default.addObserver(
            forName: .AVAudioEngineConfigurationChange,
            object: engine,
            queue: nil
        ) { [weak self, weak engine] _ in
            guard let self, let engine else { return }
            self.audioQueue.async { [weak self, weak engine] in
                guard let self, let engine else { return }
                self.handleConfigurationChangeOnQueue(gen: gen, changedEngine: engine)
            }
        }
    }

    /// Seamlessly recovers capture when macOS CoreAudio reconfigures the audio graph mid-recording
    /// (most commonly Bluetooth headsets like Shokz / AirPods switching from A2DP to HFP/SCO).
    private func handleConfigurationChangeOnQueue(gen: UInt64, changedEngine: AVAudioEngine) {
        guard currentGeneration() == gen, self.engine === changedEngine else { return }
        guard configRestartCount < Self.maxConfigRestarts else {
            voiceLog.error("AVAudioEngine configuration changed too many times; giving up restart")
            return
        }
        configRestartCount += 1
        let sink = self.activeSink
        let handle = sink?.currentTargetHandle
        voiceLog.info(
            "AVAudioEngine configuration changed (attempt \(self.configRestartCount, privacy: .public)); rebuilding capture for live Bluetooth/HAL route"
        )
        do {
            try startEngineOnQueueWithRetry(handle: handle, gen: gen, reuseSink: sink)
        } catch {
            voiceLog.error("AVAudioEngine recovery after route change failed: \(error.localizedDescription, privacy: .public)")
        }
    }

    /// Rebuilds the engine once if no PCM frames arrive within 750 ms of promotion (recovers a
    /// silently wedged Bluetooth HFP tap after initial SCO link bring-up, GitHub #102).
    private func scheduleZeroAudioWatchdog(gen: UInt64, expectedEngine: AVAudioEngine) {
        audioQueue.asyncAfter(deadline: .now() + .milliseconds(Self.zeroAudioWatchdogMs)) { [weak self, weak expectedEngine] in
            guard let self, let expectedEngine else { return }
            guard self.currentGeneration() == gen,
                  self.engine === expectedEngine,
                  !self.zeroAudioRecoveryAttempted,
                  let sink = self.activeSink,
                  !sink.hasReceivedAudio else {
                return
            }
            self.zeroAudioRecoveryAttempted = true
            let handle = sink.currentTargetHandle
            voiceLog.warning(
                "Voice capture received 0 PCM frames after \(Self.zeroAudioWatchdogMs, privacy: .public)ms; rebuilding AVAudioEngine for external mic"
            )
            do {
                try self.startEngineOnQueueWithRetry(handle: handle, gen: gen, reuseSink: sink)
            } catch {
                voiceLog.error("Zero-audio recovery rebuild failed: \(error.localizedDescription, privacy: .public)")
            }
        }
    }

    private func stopOnQueue(preserveSink: Bool) {
        if let observer = configObserver {
            NotificationCenter.default.removeObserver(observer)
            configObserver = nil
        }
        if !preserveSink {
            activeSink?.invalidate()
            activeSink = nil
            configRestartCount = 0
            zeroAudioRecoveryAttempted = false
        }
        guard let engine else { return }
        _ = chime_objc_try({
            engine.stop()
            engine.inputNode.removeTap(onBus: 0)
        }, nil)
        self.engine = nil
    }
}

