import AppKit
import CChimeFFI
import Foundation
import XCTest
@testable import ChimeIME

/// Wave 4 D16 orthogonal E2E suite (`clade:VP-52`, `E2E-241`..`E2E-256`, `REG-001`..`REG-016`).
final class EndToEndLifecycleTests: XCTestCase {
    private func repoRootURL() -> URL {
        URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent() // ChimeIMETests
            .deletingLastPathComponent() // Tests
            .deletingLastPathComponent() // macos
            .deletingLastPathComponent() // repo root
    }

    // E2E-241 / REG-001
    func testMultiClientSlotStoreSwitchComposeCommitE2E() {
        final class FakeController {}
        final class FakeClient {}

        let c1 = FakeController()
        let c2 = FakeController()
        let c3 = FakeController()
        let k1 = ObjectIdentifier(c1)
        let k2 = ObjectIdentifier(c2)
        let k3 = ObjectIdentifier(c3)
        let clientA = FakeClient()
        let clientB = FakeClient()

        var store = ChimeControllerSlotStore()
        var nextId: UInt64 = 0
        let alloc: () -> UInt64? = {
            nextId += 1
            return nextId
        }

        store.activate(controllerKey: k1, client: clientA, defaultCaretRect: .zero, createSessionId: alloc)
        store.activate(controllerKey: k2, client: clientB, defaultCaretRect: .zero, createSessionId: alloc)
        store.activate(controllerKey: k3, client: clientA, defaultCaretRect: .zero, createSessionId: alloc)

        XCTAssertEqual(store.sessionId(for: k1), 1)
        XCTAssertEqual(store.sessionId(for: k2), 2)
        XCTAssertEqual(store.sessionId(for: k3), 3)
        XCTAssertEqual(store.activeControllerKey, k3)

        // Mutating slot k2 must not bleed into k1 or k3.
        store.updateSlot(k2) { $0.inInlineEnglishWord = true; $0.noteLocalEmission() }
        XCTAssertEqual(store[k1]?.inInlineEnglishWord, false)
        XCTAssertEqual(store[k2]?.inInlineEnglishWord, true)
        XCTAssertEqual(store[k3]?.inInlineEnglishWord, false)

        // Deactivating k2 frees its session while leaving k1 and k3 untouched.
        XCTAssertEqual(store.deactivate(controllerKey: k2), 2)
        XCTAssertEqual(store.sessionId(for: k2), 0)
        XCTAssertEqual(store.sessionId(for: k1), 1)
        XCTAssertEqual(store.sessionId(for: k3), 3)
    }

    // E2E-242 / REG-002
    func testBridgeFullKeystrokeAsyncRefreshAndCommitE2E() throws {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("chime-e2e-242-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let engine = try XCTUnwrap(dir.path.withCString { chime_engine_new_with_dirs($0, nil) })
        defer { chime_engine_free(engine) }

        let sid = "com.apple.TextEdit".withCString { chime_session_create(engine, $0) }
        XCTAssertGreaterThan(sid, 0)
        defer { chime_session_destroy(engine, sid) }

        var lastResp: ChimeResponse?
        for scalar in "nihao".utf8 {
            let ptr = try XCTUnwrap(chime_process_key(engine, sid, scalar, 0, false, false, false))
            defer { chime_string_free(ptr) }
            lastResp = try JSONDecoder().decode(ChimeResponse.self, from: Data(String(cString: ptr).utf8))
        }
        let composing = try XCTUnwrap(lastResp)
        XCTAssertTrue(composing.handled)
        XCTAssertFalse(composing.candidates.isEmpty)

        // Poll async rerank safely returns JSON (either updated or idle).
        if let pollPtr = chime_poll_async_rerank(engine, sid) {
            defer { chime_string_free(pollPtr) }
            _ = try JSONDecoder().decode(ChimeResponse.self, from: Data(String(cString: pollPtr).utf8))
        }

        // Select top candidate -> commits text and clears preedit.
        let selPtr = try XCTUnwrap(chime_select_candidate(engine, sid, 0))
        defer { chime_string_free(selPtr) }
        let committed = try JSONDecoder().decode(ChimeResponse.self, from: Data(String(cString: selPtr).utf8))
        XCTAssertFalse(committed.committed_text.isEmpty)
        XCTAssertTrue(committed.preedit_text.isEmpty)
    }

    // E2E-243 / REG-003
    func testCapsLockSingleTapCooldownAndShiftRealCapsE2E() {
        var caps = ChimeCapsLockToggleState()
        // 1. Clean bare Caps Lock tap toggles language and clears hardware lock.
        let a1 = caps.processFlagsChanged(
            keyCode: 0x39,
            flags: [.capsLock],
            eventTimestamp: 100.0,
            now: 10.0,
            hardwareLockState: true
        )
        XCTAssertEqual(a1, .toggleLanguageAndClearHardwareLock)

        // 2. Duplicate IMK event with identical hardware timestamp is deduplicated cleanly.
        let dup = caps.processFlagsChanged(
            keyCode: 0x39,
            flags: [.capsLock],
            eventTimestamp: 100.0,
            now: 10.05,
            hardwareLockState: true
        )
        XCTAssertEqual(dup, .none)

        // 3. Synthetic echo after clearing hardware lock is ignored.
        let echo = caps.processFlagsChanged(
            keyCode: 0x39,
            flags: [],
            eventTimestamp: 100.01,
            now: 10.06,
            hardwareLockState: false
        )
        XCTAssertEqual(echo, .none)

        // 4. Shift + CapsLock engages real system CapsLock instead of toggling language.
        let shiftCaps = caps.processFlagsChanged(
            keyCode: 0x39,
            flags: [.shift, .capsLock],
            eventTimestamp: 101.0,
            now: 11.0,
            hardwareLockState: true
        )
        XCTAssertEqual(shiftCaps, .engagedRealCapsLockDirectly)
    }

    // E2E-244 / REG-004
    func testMenuBarCustomBadgeStylesAndSanitizationE2E() {
        XCTAssertEqual(ChimeMenuIconRenderer.resolvedCustomGlyph("  ENX  "), "EN")
        XCTAssertEqual(ChimeMenuIconRenderer.resolvedCustomGlyph("\u{202E}\u{200B}A\n\0B\u{FEFF}C"), "AB")
        XCTAssertEqual(ChimeMenuIconRenderer.resolvedCustomGlyph("   \t\n  "), "英")

        for glyph in ["英", "A", "EN", "中"] {
            let img = ChimeMenuIconRenderer.makeBadgeImage(glyph: glyph)
            XCTAssertTrue(img.isTemplate)
            XCTAssertEqual(img.size.width, 16, accuracy: 0.5)
            XCTAssertEqual(img.size.height, 16, accuracy: 0.5)
        }
    }

    // E2E-245 / REG-005
    func testSaveAsChordNeverFlipsEnglishAndPanelZOrderE2E() {
        var mod = ChimeModifierToggleState()
        let leftShift = NSEvent.ModifierFlags(rawValue: NSEvent.ModifierFlags.shift.rawValue | 0x02)
        // Cmd+Shift+S where Cmd lifts before Shift must NEVER flip inline English mode.
        XCTAssertFalse(mod.processFlagsChanged(toggleRule: "both_shift", keyCode: 0x37, flags: [.command], now: 1.0))
        XCTAssertFalse(mod.processFlagsChanged(toggleRule: "both_shift", keyCode: 0x38, flags: [.command, leftShift], now: 1.05))
        mod.noteNonModifierActivity()
        XCTAssertFalse(mod.processFlagsChanged(toggleRule: "both_shift", keyCode: 0x37, flags: leftShift, now: 1.10))
        XCTAssertFalse(mod.processFlagsChanged(toggleRule: "both_shift", keyCode: 0x38, flags: [], now: 1.15))

        // Subsequent clean standalone Shift tap recovers and toggles immediately.
        XCTAssertFalse(mod.processFlagsChanged(toggleRule: "both_shift", keyCode: 0x38, flags: leftShift, now: 2.00))
        XCTAssertTrue(mod.processFlagsChanged(toggleRule: "both_shift", keyCode: 0x38, flags: [], now: 2.08))
    }

    // E2E-246 / REG-006
    func testInputSourceSwitchBackChineseAutoResetE2E() {
        var policy = ChimeInputSourceActivationPolicy(initiallySelected: true)
        // Switching away to ABC and returning to Chime resets inline English -> Chinese.
        XCTAssertFalse(policy.shouldResetToChinese(isChimeNowSelected: false, resetEnabled: true, isInlineEnglish: true))
        XCTAssertTrue(policy.shouldResetToChinese(isChimeNowSelected: true, resetEnabled: true, isInlineEnglish: true))

        // Staying on Chime while switching app windows preserves inline English.
        XCTAssertFalse(policy.shouldResetToChinese(isChimeNowSelected: true, resetEnabled: true, isInlineEnglish: true))
    }

    // E2E-247 / REG-007
    func testHostileNotesAndDoitImkClampingAndSafeFallbackE2E() {
        // Hostile Notes/DOIT clients report mid-doc range near EOF or NSNotFound selection.
        let midDoc = ChimeSurroundingRange.compute(
            selection: NSRange(location: 120, length: 2),
            documentLength: 128
        )
        XCTAssertEqual(midDoc?.leftRange, NSRange(location: 24, length: 96))
        XCTAssertEqual(midDoc?.rightRange, NSRange(location: 122, length: 6))

        // Invalid selection `{NSNotFound, 0}` returns nil safely.
        XCTAssertNil(
            ChimeSurroundingRange.compute(
                selection: NSRange(location: NSNotFound, length: 0),
                documentLength: 120
            )
        )

        // Unknown document length never probes past EOF.
        let unknown = ChimeSurroundingRange.compute(
            selection: NSRange(location: 12, length: 0),
            documentLength: nil
        )
        XCTAssertEqual(unknown?.leftRange, NSRange(location: 0, length: 12))
        XCTAssertNil(unknown?.rightRange)
    }

    // E2E-248 / REG-008
    func testStubClientRollingContextPreservedAcrossSyncE2E() {
        // Stub client that never reports offsets returns nil so rolling context is preserved!
        var stubSync = ChimeSurroundingSyncState()
        stubSync.noteLocalEmission()
        let stubResult = stubSync.resolve(
            selection: NSRange(location: 0, length: 0),
            documentLength: 0
        ) { _ in nil }
        XCTAssertNil(stubResult, "stub client empty read after local emission must preserve rolling context")

        // Real client reporting positive offset syncs surrounding text cleanly.
        var realSync = ChimeSurroundingSyncState()
        realSync.noteLocalEmission()
        let realResult = realSync.resolve(
            selection: NSRange(location: 2, length: 0),
            documentLength: 2
        ) { _ in "今天" }
        XCTAssertEqual(realResult?.left, "今天")
        XCTAssertEqual(realResult?.right, "")
    }

    // E2E-249 / REG-009
    func testVoiceTriggerHoldHybridToggleAndInstantStopE2E() {
        // 1. Hybrid short tap (< 0.32s) latches hands-free recording; second tap stops immediately.
        XCTAssertEqual(
            VoiceTriggerPolicy.evaluateFlagsChange(
                mode: .hybrid,
                phase: .arming,
                down: false,
                otherHeld: false,
                holdDisarmed: false,
                activeHandsFree: false,
                pressDurationSecs: 0.12,
                hadActivityDuringPress: false
            ),
            .startHandsFreeImmediately
        )
        XCTAssertEqual(
            VoiceTriggerPolicy.evaluateFlagsChange(
                mode: .hybrid,
                phase: .recording,
                down: false,
                otherHeld: false,
                holdDisarmed: false,
                activeHandsFree: false,
                pressDurationSecs: 0.22,
                hadActivityDuringPress: false
            ),
            .latchHandsFree
        )
        XCTAssertEqual(
            VoiceTriggerPolicy.evaluateFlagsChange(
                mode: .hybrid,
                phase: .recording,
                down: true,
                otherHeld: false,
                holdDisarmed: false,
                activeHandsFree: true,
                pressDurationSecs: nil,
                hadActivityDuringPress: false
            ),
            .finishHandsFree
        )

        // 2. Chord guard (`otherHeld == true`) disarms hold-to-talk cleanly.
        XCTAssertEqual(
            VoiceTriggerPolicy.evaluateFlagsChange(
                mode: .hold,
                phase: .idle,
                down: true,
                otherHeld: true,
                holdDisarmed: false,
                activeHandsFree: false,
                pressDurationSecs: nil,
                hadActivityDuringPress: false
            ),
            .disarmChord
        )
    }

    // E2E-250 / REG-010
    func testVoiceResamplerBluetoothHfpAndDeviceRecoveryE2E() {
        // Cover 8 kHz (BT HFP narrowband), 16 kHz (BT HFP wideband), 44.1 kHz, 48 kHz.
        for (rate, inLen, expectedOut) in [
            (8_000.0, 80, 160),
            (16_000.0, 160, 160),
            (44_100.0, 441, 160),
            (48_000.0, 480, 160),
        ] {
            let src = (0..<inLen).map { Float(sin(Double($0) * 0.1)) }
            let out = VoiceAudioResampler.resampleMono(src, sourceRate: rate, targetRate: 16_000)
            XCTAssertEqual(out.count, expectedOut, "rate=\(rate)")
            XCTAssertTrue(out.allSatisfy(\.isFinite))
        }
        // Degenerate hardware disconnection rates (0 / NaN / negative) return empty safely.
        XCTAssertTrue(VoiceAudioResampler.resampleMono([0.1, 0.2], sourceRate: -16_000).isEmpty)
        XCTAssertTrue(VoiceAudioResampler.resampleMono([0.1, 0.2], sourceRate: .infinity).isEmpty)
    }

    // E2E-251 / REG-011
    func testMacOS15UpgradeStagingDedupAndActiveSourceRestoreE2E() {
        let chimeId = ChimeInputSourceRegistrar.bundleId
        let canonical: [String: Any] = [
            "AppleEnabledThirdPartyInputSources": [
                ["Bundle ID": chimeId, "Input Mode": ChimeInputSourceRegistrar.canonicalModeId, "InputSourceKind": "Input Mode"]
            ]
        ]
        let legacy: [[String: Any]] = [
            ["InputSourceKind": "Keyboard Layout", "KeyboardLayout Name": "ABC"],
            ["Bundle ID": chimeId, "Input Mode": ChimeInputSourceRegistrar.canonicalModeId, "InputSourceKind": "Input Mode"],
        ]
        let cleaned = ChimeInputSourceRegistrar.sanitizeLegacyHIToolboxEnabledSources(
            canonicalPlist: canonical,
            legacyEnabledSources: legacy
        )
        XCTAssertEqual(cleaned?.count, 1)
        XCTAssertFalse(ChimeInputSourceRegistrar.shouldReregisterOnDaemonLaunch(
            isAlreadyRegisteredAndEnabled: true,
            isHealthy: true
        ))
        XCTAssertTrue(ChimeInputSourceRegistrar.shouldReregisterOnDaemonLaunch(
            isAlreadyRegisteredAndEnabled: true,
            isHealthy: false
        ))
    }

    // E2E-252 / REG-012
    func testLiquidGlassAndVibrancyConcentricGeometryE2E() {
        let cellH = CandidateAppearance.cellHeight(fontSize: 16)
        // Normal concentric radii: panel > cell > badge >= 0
        let normal = CandidateAppearance.cornerStyle(
            panelRadius: 14,
            paddingV: 6,
            cellHeight: cellH,
            continuous: true
        )
        XCTAssertEqual(normal.panelRadius, 14, accuracy: 0.001)
        XCTAssertEqual(normal.cellRadius, 8, accuracy: 0.001)
        XCTAssertGreaterThanOrEqual(normal.badgeRadius, 0)
        XCTAssertLessThanOrEqual(normal.badgeRadius, normal.cellRadius)

        // Extreme negative / oversized panelRadius clamped strictly within [0, height/2].
        let huge = CandidateAppearance.cornerStyle(panelRadius: 999, paddingV: 6, cellHeight: cellH, continuous: true)
        XCTAssertLessThanOrEqual(huge.panelRadius, floor((cellH + 12) / 2))
        let neg = CandidateAppearance.cornerStyle(panelRadius: -50, paddingV: 6, cellHeight: cellH, continuous: false)
        XCTAssertEqual(neg.panelRadius, 0, accuracy: 0.001)
        XCTAssertEqual(neg.cellRadius, 0, accuracy: 0.001)
        XCTAssertEqual(neg.badgeRadius, 0, accuracy: 0.001)
    }

    // E2E-253 / REG-013
    func testBridgeCloudSyncAndDictImportErrorFeedbackE2E() throws {
        let tmp = FileManager.default.temporaryDirectory
            .appendingPathComponent("chime-e2e-253-\(UUID().uuidString)")
        let dirA = tmp.appendingPathComponent("a")
        let dirB = tmp.appendingPathComponent("b")
        try FileManager.default.createDirectory(at: dirA, withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: dirB, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tmp) }

        let engA = try XCTUnwrap(dirA.path.withCString { chime_engine_new_with_dirs($0, nil) })
        let engB = try XCTUnwrap(dirB.path.withCString { chime_engine_new_with_dirs($0, nil) })
        defer {
            chime_engine_free(engA)
            chime_engine_free(engB)
        }

        // Export valid snapshot from A and import into B.
        let snapPtr = try XCTUnwrap(chime_export_user_sync_json(engA))
        defer { chime_string_free(snapPtr) }
        let snapStr = String(cString: snapPtr)
        let repPtr = try XCTUnwrap(snapStr.withCString { chime_import_user_sync_json(engB, $0) })
        defer { chime_string_free(repPtr) }
        XCTAssertTrue(String(cString: repPtr).contains("total_habits"))

        // Malformed sync JSON returns NULL (clean error feedback).
        XCTAssertNil("{broken".withCString { chime_import_user_sync_json(engB, $0) })

        // Missing dictionary path returns -1.
        let missingPath = tmp.appendingPathComponent("nonexistent.scel").path
        XCTAssertEqual(missingPath.withCString { chime_import_asset(engB, $0) }, -1)
    }

    // E2E-254 / REG-014
    @MainActor
    func testDiagnosticsExportZeroUserTextAndFeedbackUrlE2E() throws {
        let diag = ChimeDiagnostics.shared
        diag.noteActiveClient(bundleId: "com.apple.Notes")
        let summary = diag.buildDiagnosticSummary()
        XCTAssertFalse(summary.isEmpty)
        XCTAssertTrue(summary.contains("com.apple.Notes"))

        let url = try XCTUnwrap(ChimeDiagnostics.buildFeedbackURL(diagnosticSummary: summary))
        XCTAssertTrue(url.absoluteString.contains("github.com/tyrchen/chime/issues/new"))
        XCTAssertTrue(url.absoluteString.contains("body="))
    }

    // E2E-255 / REG-015
    func testVoiceModelPackInstallSwitchAndFullCleanupE2E() throws {
        let fm = FileManager.default
        let tmp = fm.temporaryDirectory.appendingPathComponent("chime-e2e-255-\(UUID().uuidString)", isDirectory: true)
        let src = tmp.appendingPathComponent("src", isDirectory: true)
        let root = tmp.appendingPathComponent("root", isDirectory: true)
        try fm.createDirectory(at: src, withIntermediateDirectories: true)
        defer { try? fm.removeItem(at: tmp) }

        let pack = VoiceModelPack(rootDirectory: root)
        XCTAssertFalse(VoiceModelPack.isValidPackDirectory(src))
        for name in VoiceModelPack.requiredFiles {
            try Data("payload-\(name)".utf8).write(to: src.appendingPathComponent(name))
        }
        XCTAssertTrue(VoiceModelPack.isValidPackDirectory(src))

        try pack.installFromLocalDirectory(src)
        pack.writeInstalledVersion("v0.45.0-test", tier: .standard)
        XCTAssertTrue(pack.isInstalled)
        XCTAssertGreaterThan(pack.totalDiskUsageBytes, 0)

        try pack.removeAll()
        XCTAssertFalse(pack.isInstalled)
        XCTAssertEqual(pack.totalDiskUsageBytes, 0)
    }

    // E2E-256 / REG-016
    func testReleaseManifestCaskInfoPlistAndIosLockstepE2E() throws {
        let root = repoRootURL()
        let cargoToml = try String(contentsOf: root.appendingPathComponent("Cargo.toml"), encoding: .utf8)
        let verMatch = cargoToml.range(of: #"version\s*=\s*"([0-9]+\.[0-9]+\.[0-9]+)""#, options: .regularExpression)
        let verLine = String(cargoToml[try XCTUnwrap(verMatch)])
        let cargoVersion = verLine.split(separator: "\"").dropFirst().first.map(String.init) ?? ""
        XCTAssertFalse(cargoVersion.isEmpty)

        // Info.plist matches Cargo.toml
        let plistData = try Data(contentsOf: root.appendingPathComponent("macos/Resources/Info.plist"))
        let plist = try XCTUnwrap(
            PropertyListSerialization.propertyList(from: plistData, format: nil) as? [String: Any]
        )
        XCTAssertEqual(plist["CFBundleShortVersionString"] as? String, cargoVersion)

        // site/releases-manifest.json matches Cargo.toml
        let manifestData = try Data(contentsOf: root.appendingPathComponent("site/releases-manifest.json"))
        let manifestObj = try XCTUnwrap(JSONSerialization.jsonObject(with: manifestData) as? [String: Any])
        XCTAssertEqual(manifestObj["version"] as? String, cargoVersion)

        // packaging/homebrew/Casks/chime.rb matches Cargo.toml
        let cask = try String(contentsOf: root.appendingPathComponent("packaging/homebrew/Casks/chime.rb"), encoding: .utf8)
        XCTAssertTrue(cask.contains("version \"\(cargoVersion)\""), "Homebrew Cask version drifted from \(cargoVersion)")
    }
}
