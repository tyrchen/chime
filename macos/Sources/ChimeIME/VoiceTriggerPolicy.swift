import AppKit
import Foundation

/// Pure matcher for hold-to-talk modifier keys, handling stripped device bits from IMK IPC.
public struct VoiceHotkeySpec: Sendable, Equatable {
    public let keyCodes: [UInt16]
    public let flag: NSEvent.ModifierFlags
    public let deviceMask: UInt
    public let label: String

    public static let allDeviceMasks: UInt = 0x01 | 0x02 | 0x04 | 0x08 | 0x10 | 0x20 | 0x40 | 0x2000
    public static let chordModifiers: NSEvent.ModifierFlags = [.shift, .control, .option, .command, .function]

    public static func spec(for hotkey: String) -> VoiceHotkeySpec {
        switch hotkey {
        case "left_option":
            VoiceHotkeySpec(keyCodes: [0x3A], flag: .option, deviceMask: 0x20, label: "左 ⌥")
        case "any_option":
            VoiceHotkeySpec(keyCodes: [0x3A, 0x3D], flag: .option, deviceMask: 0x20 | 0x40, label: "⌥")
        case "right_command":
            VoiceHotkeySpec(keyCodes: [0x36], flag: .command, deviceMask: 0x10, label: "右 ⌘")
        case "right_control":
            VoiceHotkeySpec(keyCodes: [0x3E], flag: .control, deviceMask: 0x2000, label: "右 ⌃")
        case "fn":
            VoiceHotkeySpec(keyCodes: [0x3F], flag: .function, deviceMask: 0, label: "Fn")
        default:
            VoiceHotkeySpec(keyCodes: [0x3D], flag: .option, deviceMask: 0x40, label: "右 ⌥")
        }
    }

    /// Evaluates whether this hotkey is currently pressed using event flags, optional hardware
    /// fallback flags (when IMK strips low NX device bits), and the `keyCode`.
    public func isDown(
        keyCode: UInt16,
        flags: NSEvent.ModifierFlags,
        hardwareRawFlags: UInt = 0,
        previousDown: Bool = false
    ) -> Bool {
        guard flags.contains(flag) else { return false }
        let raw = flags.rawValue
        let effectiveDeviceBits: UInt = if (raw & Self.allDeviceMasks) != 0 {
            raw & Self.allDeviceMasks
        } else {
            hardwareRawFlags & Self.allDeviceMasks
        }
        if deviceMask != 0 && effectiveDeviceBits != 0 {
            return (effectiveDeviceBits & deviceMask) != 0
        }
        if keyCodes.contains(keyCode) {
            return true
        }
        if deviceMask == (0x20 | 0x40) || deviceMask == 0 {
            return true
        }
        return previousDown
    }

    public func hasOtherChordModifiers(_ flags: NSEvent.ModifierFlags) -> Bool {
        !flags.intersection(Self.chordModifiers.subtracting(flag)).isEmpty
    }
}

/// Decoded flight-recorder telemetry from `chime_voice_snapshot`.
struct VoiceDebugTraceDTO: Decodable {
    let pass1_draft: String?
    let rag_terms: [String]?
    let pass2_raw: String?
    let noop_guarded: Bool?
    let pass1_ms: UInt64?
    let pass2_ms: UInt64?
    let audio_ms: UInt64?
    let wav_path: String?
    let model_version: String?
    let stage_trace: String?
}

/// Decoded JSON snapshot from `chime_voice_snapshot`.
struct VoiceSnapshotDTO: Decodable {
    let state: String
    let text: String
    let level: Float
    let elapsed_ms: UInt64
    let busy: Bool
    let loading_model: Bool?
    let error: String?
    let limit_reached: Bool
    let commit_chunks: [String]?
    let replace_prev: Bool?
    let noop: Bool?
    let native_written: Bool?
    let debug: VoiceDebugTraceDTO?
}


/// Trigger behavior for the voice dictation hotkey (`GitHub #87`).
public enum VoiceTriggerMode: String, Sendable, Equatable {
    /// Traditional hold-to-talk: hold past threshold to record, release to finish.
    case hold
    /// Typeless-style dual mode: short clean tap toggles hands-free recording; long hold finishes on release.
    case hybrid
    /// Pure toggle mode: clean tap or hold starts hands-free recording; next clean press finishes.
    case toggle

    public static func resolve(_ raw: String) -> VoiceTriggerMode {
        switch raw.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() {
        case "hybrid", "tap_or_hold", "typeless": return .hybrid
        case "toggle", "tap": return .toggle
        default: return .hold
        }
    }
}

/// Deterministic state transition action produced by [`VoiceTriggerPolicy`].
public enum VoiceTriggerDecision: Equatable, Sendable {
    case none
    case beginArming
    case disarmChord
    case cancelArming
    case startHandsFreeImmediately
    case latchHandsFree
    case finishHold
    case finishHandsFree
    case queueReArm
    case clearPendingReArm
}

/// Pure, unit-testable state machine governing hold-to-talk, Typeless-style hybrid tap/hold, and
/// pure toggle voice dictation triggers (`GitHub #87`).
public enum VoiceTriggerPolicy {
    /// Maximum press-to-release duration (seconds) treated as a short tap in `.hybrid` mode.
    public static let hybridTapMaxSecs: Double = 0.32

    public enum PhaseKind: Equatable, Sendable {
        case idle
        case arming
        case recording
        case finishing
    }

    public static func evaluateFlagsChange(
        mode: VoiceTriggerMode,
        phase: PhaseKind,
        down: Bool,
        otherHeld: Bool,
        holdDisarmed: Bool,
        activeHandsFree: Bool,
        pressDurationSecs: Double?,
        hadActivityDuringPress: Bool
    ) -> VoiceTriggerDecision {
        switch phase {
        case .idle:
            if down && !otherHeld && !holdDisarmed {
                return .beginArming
            }
            if down && otherHeld {
                return .disarmChord
            }
            return .none
        case .arming:
            if otherHeld {
                return .disarmChord
            }
            if !down {
                if !hadActivityDuringPress && (mode == .hybrid || mode == .toggle) {
                    return .startHandsFreeImmediately
                }
                return .cancelArming
            }
            return .none
        case .recording:
            if activeHandsFree {
                if down && !otherHeld && !holdDisarmed {
                    return .finishHandsFree
                }
                return .none
            }
            if !down {
                if mode == .toggle {
                    return .latchHandsFree
                }
                if mode == .hybrid,
                   !hadActivityDuringPress,
                   let dur = pressDurationSecs,
                   dur < hybridTapMaxSecs
                {
                    return .latchHandsFree
                }
                return .finishHold
            }
            return .none
        case .finishing:
            if down && !otherHeld {
                return .queueReArm
            }
            return .clearPendingReArm
        }
    }
}

