import AppKit
import CoreGraphics
import CoreText
import Foundation
import IOKit.hidsystem
import os

#if DEBUG
internal let capsLockLog = Logger(subsystem: "app.tyrchen.inputmethod.Chime", category: "caps_lock")
#endif

/// Renders a crisp 16×16pt monochrome template menu bar icon (rounded-squircle outline + centered
/// 1–2 character glyph) matching `menu_icon.pdf` for configurable English-mode status display.
public enum ChimeMenuIconRenderer {
    public static func resolvedCustomGlyph(_ raw: String) -> String {
        let filteredScalars = raw.unicodeScalars.filter { scalar in
            if CharacterSet.controlCharacters.contains(scalar)
                || CharacterSet.whitespacesAndNewlines.contains(scalar)
            {
                return false
            }
            let v = scalar.value
            // Reject zero-width / format chars and Unicode BiDi override/isolate controls.
            if (0x200B...0x200F).contains(v)
                || (0x202A...0x202E).contains(v)
                || (0x2060...0x2069).contains(v)
                || v == 0xFEFF
            {
                return false
            }
            return true
        }
        let cleaned = String(String.UnicodeScalarView(filteredScalars))
        guard !cleaned.isEmpty else { return "英" }
        return String(cleaned.prefix(2))
    }

    public static func makeBadgeImage(glyph: String) -> NSImage {
        let label = resolvedCustomGlyph(glyph)
        let size = NSSize(width: 16, height: 16)
        let image = NSImage(size: size, flipped: false) { _ in
            guard let ctx = NSGraphicsContext.current?.cgContext else { return false }
            let black = CGColor(srgbRed: 0.0, green: 0.0, blue: 0.0, alpha: 1.0)
            ctx.setStrokeColor(black)
            ctx.setFillColor(black)

            let framePath = CGPath(
                roundedRect: CGRect(x: 1.0, y: 1.0, width: 14.0, height: 14.0),
                cornerWidth: 3.5,
                cornerHeight: 3.5,
                transform: nil
            )
            ctx.addPath(framePath)
            ctx.setLineWidth(1.25)
            ctx.strokePath()

            let fontSize: CGFloat = label.count <= 1 ? 9.4 : 7.2
            let font = NSFont(name: "PingFangSC-Semibold", size: fontSize)
                ?? NSFont.systemFont(ofSize: fontSize, weight: .semibold)
            let attrs: [NSAttributedString.Key: Any] = [
                .font: font,
                .foregroundColor: NSColor.black
            ]
            let attrStr = NSAttributedString(string: label, attributes: attrs)
            let line = CTLineCreateWithAttributedString(attrStr)
            let bounds = CTLineGetBoundsWithOptions(line, .useGlyphPathBounds)
            if bounds.width > 0 && bounds.height > 0 {
                // Clamp glyph rendering cleanly inside the 11.2×11.2 pt interior safe box so
                // wide 2-character CJK labels never overflow the rounded border.
                let maxInterior: CGFloat = 11.2
                let scale = min(1.0, maxInterior / bounds.width, maxInterior / bounds.height)
                let drawnWidth = bounds.width * scale
                let drawnHeight = bounds.height * scale
                let tx = (16.0 - drawnWidth) / 2.0 - bounds.minX * scale
                let ty = (16.0 - drawnHeight) / 2.0 - bounds.minY * scale
                ctx.saveGState()
                ctx.addPath(framePath)
                ctx.clip()
                ctx.translateBy(x: tx, y: ty)
                ctx.scaleBy(x: scale, y: scale)
                ctx.textMatrix = .identity
                ctx.textPosition = .zero
                CTLineDraw(line, ctx)
                ctx.restoreGState()
            }
            return true
        }
        image.isTemplate = true
        return image
    }
}

/// Zero-permission IOKit bridge for reading and clearing the macOS hardware Caps Lock lock state.
public enum ChimeHardwareCapsLock {
    public static func getLockState() -> Bool? {
        let service = IOServiceGetMatchingService(
            kIOMainPortDefault,
            IOServiceMatching(kIOHIDSystemClass)
        )
        guard service != IO_OBJECT_NULL else { return nil }
        defer { IOObjectRelease(service) }

        var connect: io_connect_t = 0
        guard IOServiceOpen(
            service,
            mach_task_self_,
            UInt32(kIOHIDParamConnectType),
            &connect
        ) == KERN_SUCCESS else {
            return nil
        }
        defer { IOServiceClose(connect) }

        var state = false
        guard IOHIDGetModifierLockState(
            connect,
            Int32(kIOHIDCapsLockState),
            &state
        ) == KERN_SUCCESS else {
            return nil
        }
        return state
    }

    @discardableResult
    public static func setLockState(_ enabled: Bool) -> Bool {
        let service = IOServiceGetMatchingService(
            kIOMainPortDefault,
            IOServiceMatching(kIOHIDSystemClass)
        )
        guard service != IO_OBJECT_NULL else { return false }
        defer { IOObjectRelease(service) }

        var connect: io_connect_t = 0
        guard IOServiceOpen(
            service,
            mach_task_self_,
            UInt32(kIOHIDParamConnectType),
            &connect
        ) == KERN_SUCCESS else {
            return false
        }
        defer { IOServiceClose(connect) }

        return IOHIDSetModifierLockState(
            connect,
            Int32(kIOHIDCapsLockState),
            enabled
        ) == KERN_SUCCESS
    }

    private static let hidutilQueue = DispatchQueue(
        label: "app.tyrchen.chime.hidutil",
        qos: .utility
    )

    /// Executes `/usr/bin/hidutil` directly (no shell) with a bounded timeout to prevent hangs.
    private static func runHidutil(
        arguments: [String],
        timeoutSeconds: TimeInterval = 3.0,
        captureOutput: Bool = false
    ) -> String? {
        let proc = Process()
        proc.executableURL = URL(fileURLWithPath: "/usr/bin/hidutil")
        proc.arguments = arguments
        let outPipe: Pipe? = captureOutput ? Pipe() : nil
        proc.standardOutput = outPipe ?? FileHandle.nullDevice
        proc.standardError = FileHandle.nullDevice
        let done = DispatchSemaphore(value: 0)
        proc.terminationHandler = { _ in done.signal() }
        do {
            try proc.run()
        } catch {
            return nil
        }
        if done.wait(timeout: .now() + timeoutSeconds) == .timedOut {
            proc.terminate()
            return nil
        }
        guard proc.terminationStatus == 0 else { return nil }
        guard let outPipe else { return "" }
        let data = outPipe.fileHandleForReading.readDataToEndOfFile()
        return String(data: data, encoding: .utf8)?.trimmingCharacters(in: .whitespacesAndNewlines)
    }

    /// Parses a non-negative integer delay (ms) from `hidutil property --get CapsLockDelayOverride`.
    public static func parseDelayOverrideMs(_ output: String?) -> Int? {
        guard let output, !output.isEmpty else { return nil }
        for line in output.split(whereSeparator: \.isNewline) {
            let trimmed = line.trimmingCharacters(in: .whitespacesAndNewlines)
            if let value = Int(trimmed), (0...200).contains(value) {
                return value
            }
        }
        return nil
    }

    /// Reads the current `CapsLockDelayOverride` value (in ms) if available, then applies `0` on a
    /// dedicated serial queue so concurrent config toggles never race.
    public static func enableZeroDelayOverride(
        onSavedPrevious: (@Sendable (Int) -> Void)? = nil
    ) {
        hidutilQueue.async {
            let prev = parseDelayOverrideMs(
                runHidutil(
                    arguments: ["property", "--matching", "keyboard", "--get", "CapsLockDelayOverride"],
                    timeoutSeconds: 2.0,
                    captureOutput: true
                )
            )
            if let prev, prev > 0 {
                onSavedPrevious?(prev)
            }
            _ = runHidutil(
                arguments: ["property", "--matching", "keyboard", "--set", "{\"CapsLockDelayOverride\":0}"],
                timeoutSeconds: 3.0
            )
        }
    }

    /// Restores macOS's HID Caps Lock activation delay (`CapsLockDelayOverride`, in ms) on the
    /// dedicated serial queue (optionally synchronously with a short timeout during app exit).
    public static func setDelayOverrideMs(_ delayMs: Int, synchronous: Bool = false) {
        let clamped = max(0, min(200, delayMs))
        let payload = "{\"CapsLockDelayOverride\":\(clamped)}"
        let work: @Sendable () -> Void = {
            _ = runHidutil(
                arguments: ["property", "--matching", "keyboard", "--set", payload],
                timeoutSeconds: synchronous ? 1.0 : 3.0
            )
        }
        if synchronous {
            hidutilQueue.sync(execute: work)
        } else {
            hidutilQueue.async(execute: work)
        }
    }
}

/// Outcome of processing a Caps Lock (`.flagsChanged`, `keyCode == 0x39`) transition.
public enum ChimeCapsLockAction: Sendable, Equatable {
    case none
    case toggleLanguageAndClearHardwareLock
    case engagedRealCapsLockDirectly
    case disengagedRealCapsLock
}

/// Pure, unit-testable Caps Lock state machine separating bare Caps Lock Chinese/English toggling
/// from intentional real Caps Lock (`Shift + Caps Lock`) with kernel event-timestamp deduplication,
/// hardware lock verification, and zero Accessibility / Input Monitoring permissions.
public struct ChimeCapsLockToggleState: Sendable {
    public static let eventTimestampDedupWindow: TimeInterval = 0.005
    public static let syntheticSuppressionWindow: TimeInterval = 0.25
    public static let toggleCooldown: TimeInterval = 0.20

    public private(set) var isRealCapsLockLatched: Bool = false
    private var syntheticClearExpiresAt: TimeInterval = 0
    private var lastEventTimestamp: TimeInterval = -1
    private var lastEventCapsOn: Bool?
    private var lastToggleUptime: TimeInterval = -1

    public init() {}

    public mutating func syncExternalCapsLockState(capsOn: Bool) {
        isRealCapsLockLatched = capsOn
    }

    public mutating func reset(initialCapsLockOn: Bool = false) {
        isRealCapsLockLatched = initialCapsLockOn
        syntheticClearExpiresAt = 0
        lastEventTimestamp = -1
        lastEventCapsOn = nil
        lastToggleUptime = -1
    }

    public mutating func processFlagsChanged(
        keyCode: UInt16,
        flags: NSEvent.ModifierFlags,
        eventTimestamp: TimeInterval,
        now: TimeInterval,
        hardwareLockState: Bool? = nil
    ) -> ChimeCapsLockAction {
        guard keyCode == 0x39 else { return .none }
        let capsOn = flags.contains(.capsLock)

        // 1. Deduplicate simultaneous IMK + global/local deliveries using the hardware event
        // timestamp so slow IMK IPC stalls never re-process the same physical event.
        if eventTimestamp > 0
            && lastEventTimestamp > 0
            && abs(eventTimestamp - lastEventTimestamp) < Self.eventTimestampDedupWindow
            && lastEventCapsOn == capsOn
        {
            return .none
        }
        lastEventTimestamp = eventTimestamp
        lastEventCapsOn = capsOn

        // 2. Ignore Command/Control/Option chords.
        if flags.contains(.command) || flags.contains(.control) || flags.contains(.option) {
            return .none
        }

        // 3. `Shift + Caps Lock` explicitly engages/disengages real Caps Lock without toggling language.
        if flags.contains(.shift) {
            isRealCapsLockLatched = capsOn
            syntheticClearExpiresAt = 0
            return capsOn ? .engagedRealCapsLockDirectly : .disengagedRealCapsLock
        }

        // 4. Bare Caps Lock `capsOn == false`: exit real Caps Lock cleanly if latched, otherwise
        // ignore synthetic clear echoes and trailing key-up events.
        if !capsOn {
            if isRealCapsLockLatched {
                isRealCapsLockLatched = false
                return .disengagedRealCapsLock
            }
            if now <= syntheticClearExpiresAt {
                return .none
            }
            return .none
        }

        // 5. Bare Caps Lock `capsOn == true`: ignore stale trailing key-up events when hardware
        // lock is already cleared or within the toggle cooldown.
        if let hw = hardwareLockState, !hw {
            return .none
        }
        if lastToggleUptime >= 0 && (now - lastToggleUptime) < Self.toggleCooldown {
            return .none
        }

        isRealCapsLockLatched = false
        lastToggleUptime = now
        syntheticClearExpiresAt = now + Self.syntheticSuppressionWindow
        return .toggleLanguageAndClearHardwareLock
    }
}

/// Pure, unit-testable policy deciding whether switching input sources back to Chime should
/// automatically restore Chinese mode (GitHub #117).
///
/// Only triggers on an actual input-source transition (`other IME -> Chime`), never on normal
/// window/app focus changes while Chime remained the active input source.
public struct ChimeInputSourceActivationPolicy: Sendable {
    public private(set) var wasChimeSelected: Bool

    public init(initiallySelected: Bool = true) {
        self.wasChimeSelected = initiallySelected
    }

    public mutating func shouldResetToChinese(
        isChimeNowSelected: Bool,
        resetEnabled: Bool,
        isInlineEnglish: Bool
    ) -> Bool {
        let switchedBackToChime = !wasChimeSelected && isChimeNowSelected
        wasChimeSelected = isChimeNowSelected
        return switchedBackToChime && resetEnabled && isInlineEnglish
    }
}

/// Pure, unit-testable modifier-tap state machine for toggling inline Chinese/English mode
/// (`both_shift`, `left_shift`, `right_shift`, `both_control`, `left_control`, `right_control`,
/// `caps_lock`, `none`, GitHub #106).
public struct ChimeModifierToggleState: Sendable {
    private var modifierDownUptime: TimeInterval?
    private var modifierDownSide: UInt16?
    private var keyOrMouseDuringModifier: Bool = false
    /// Tracks whether the target modifier (`Shift` / `Control`) was already held on the prior event,
    /// preventing chord release tails (e.g., `Cmd+Shift+S` where `Cmd` lifts before `Shift`) from
    /// arming a spurious fresh tap.
    private var wasTargetDown: Bool = false
    /// Set whenever another modifier (`Cmd` / `Opt` / `Ctrl`) or key/mouse activity taints the
    /// active modifier hold; cleared only after the target modifier is completely released.
    private var chordTainted: Bool = false
    private var lastProcessedFlagsUptime: TimeInterval = 0
    private var lastProcessedFlagsMask: UInt = 0
    private var lastModeToggleUptime: TimeInterval = 0

    public init() {}

    public mutating func noteNonModifierActivity() {
        keyOrMouseDuringModifier = true
        if wasTargetDown {
            chordTainted = true
            modifierDownUptime = nil
            modifierDownSide = nil
        }
    }

    /// Processes a `.flagsChanged` event and returns `true` when a clean toggle tap occurred.
    public mutating func processFlagsChanged(
        toggleRule: String,
        keyCode: UInt16,
        flags: NSEvent.ModifierFlags,
        now: TimeInterval
    ) -> Bool {
        let rawFlags = flags.rawValue
        let cleanMask = flags.intersection(.deviceIndependentFlagsMask).rawValue
        // Deduplicate if both IMKInputController and global monitor deliver the same event
        // (comparing device-independent flags because IMK IPC often strips low device bits).
        if (now - lastProcessedFlagsUptime) < 0.055 && cleanMask == lastProcessedFlagsMask {
            return false
        }
        lastProcessedFlagsUptime = now
        lastProcessedFlagsMask = cleanMask

        if toggleRule == "none" {
            modifierDownUptime = nil
            modifierDownSide = nil
            wasTargetDown = false
            chordTainted = false
            return false
        }

        if toggleRule == "caps_lock" {
            let hasOtherMod = flags.contains(.command) || flags.contains(.control)
                || flags.contains(.option) || flags.contains(.shift)
            if hasOtherMod {
                keyOrMouseDuringModifier = true
                modifierDownUptime = nil
                return false
            }
            guard keyCode == 0x39 else { return false }
            guard (now - lastModeToggleUptime) >= 0.15 else { return false }
            lastModeToggleUptime = now
            return true
        }

        let isControlRule = toggleRule == "both_control"
            || toggleRule == "left_control"
            || toggleRule == "right_control"

        let targetFlag: NSEvent.ModifierFlags = isControlRule ? .control : .shift
        let hasOtherMod: Bool = if isControlRule {
            flags.contains(.command) || flags.contains(.shift) || flags.contains(.option)
        } else {
            flags.contains(.command) || flags.contains(.control) || flags.contains(.option)
        }
        if hasOtherMod {
            chordTainted = true
            keyOrMouseDuringModifier = true
            modifierDownUptime = nil
            modifierDownSide = nil
            wasTargetDown = flags.contains(targetFlag)
            return false
        }

        let leftKeyCode: UInt16 = isControlRule ? 0x3B : 0x38
        let rightKeyCode: UInt16 = isControlRule ? 0x3E : 0x3C
        // NX_DEVICELCTLKEYMASK = 0x0001, NX_DEVICERCTLKEYMASK = 0x2000
        // NX_DEVICELSHIFTKEYMASK = 0x0002, NX_DEVICERSHIFTKEYMASK = 0x0004
        let leftDeviceMask: UInt = isControlRule ? 0x0001 : 0x0002
        let rightDeviceMask: UInt = isControlRule ? 0x2000 : 0x0004
        let leftRule = isControlRule ? "left_control" : "left_shift"
        let rightRule = isControlRule ? "right_control" : "right_shift"

        let isLeftDeviceBit = (rawFlags & leftDeviceMask) != 0
        let isRightDeviceBit = (rawFlags & rightDeviceMask) != 0
        let targetDown = flags.contains(targetFlag)

        if targetDown {
            // If the target modifier was ALREADY held during a chord (e.g. `Cmd+Shift+S` where
            // `Cmd` releases slightly before `Shift`), or if this `.flagsChanged` originated from
            // a non-target key releasing (`keyCode` != target left/right), never arm a fresh tap!
            let isNonTargetKeyEvent = keyCode != 0
                && keyCode != 0xFFFF
                && keyCode != leftKeyCode
                && keyCode != rightKeyCode
            if wasTargetDown || chordTainted || isNonTargetKeyEvent {
                wasTargetDown = true
                chordTainted = true
                modifierDownUptime = nil
                modifierDownSide = nil
                keyOrMouseDuringModifier = true
                return false
            }

            wasTargetDown = true
            let detectedSide: UInt16 = if keyCode == leftKeyCode || isLeftDeviceBit {
                leftKeyCode
            } else if keyCode == rightKeyCode || isRightDeviceBit {
                rightKeyCode
            } else {
                0
            }
            let allowed: Bool = switch toggleRule {
            case leftRule:
                detectedSide == leftKeyCode
            case rightRule:
                detectedSide == rightKeyCode
            default:
                true
            }
            if allowed {
                modifierDownUptime = now
                modifierDownSide = detectedSide
                keyOrMouseDuringModifier = false
            } else {
                modifierDownUptime = nil
                modifierDownSide = nil
                keyOrMouseDuringModifier = true
                chordTainted = true
            }
            return false
        }

        // Target modifier (and all other modifiers) are now released: always clear press-cycle state
        // so a completed shortcut like `Cmd+S` never blocks a subsequent deliberate Shift tap.
        let downTs = modifierDownUptime
        let prevSide = modifierDownSide ?? 0
        let tainted = chordTainted || keyOrMouseDuringModifier
        wasTargetDown = false
        chordTainted = false
        modifierDownUptime = nil
        modifierDownSide = nil
        keyOrMouseDuringModifier = false

        guard let downTs, !tainted else {
            return false
        }

        if keyCode != 0 && keyCode != 0xFFFF && keyCode != leftKeyCode && keyCode != rightKeyCode {
            return false
        }
        if toggleRule == leftRule && keyCode == rightKeyCode && prevSide != leftKeyCode {
            return false
        }
        if toggleRule == rightRule && keyCode == leftKeyCode && prevSide != rightKeyCode {
            return false
        }

        guard (now - downTs) < 0.35 else { return false }
        // Hard 150ms toggle cooldown prevents double-firing across IMK + GlobalMonitor IPC.
        guard (now - lastModeToggleUptime) >= 0.15 else { return false }
        lastModeToggleUptime = now
        return true
    }
}
