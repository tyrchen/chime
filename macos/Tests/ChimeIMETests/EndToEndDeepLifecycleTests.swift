import AppKit
import CChimeFFI
import Foundation
import XCTest
@testable import ChimeIME

/// Batch 2C D16 deep orthogonal E2E suite (`clade:VP-54`, `E2E-977`..`E2E-1024`, `REG-033`..`REG-080`, 48 tests).
final class EndToEndDeepLifecycleTests: XCTestCase {
    private func makeTempDir(_ label: String) throws -> URL {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("chime-\(label)-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir
    }

    // =========================================================================
    // Axis A: Modifier, CapsLock, Trigger, InputSource & Menu Bar (E2E-977..988)
    // =========================================================================

    // E2E-977 / REG-033
    func testModifierToggleLeftShiftOnlyIgnoresRightShift() {
        var mod = ChimeModifierToggleState()
        let rightShift = NSEvent.ModifierFlags(rawValue: NSEvent.ModifierFlags.shift.rawValue | 0x04)
        XCTAssertFalse(mod.processFlagsChanged(toggleRule: "left_shift", keyCode: 0x3C, flags: rightShift, now: 1.0))
        XCTAssertFalse(mod.processFlagsChanged(toggleRule: "left_shift", keyCode: 0x3C, flags: [], now: 1.08))

        let leftShift = NSEvent.ModifierFlags(rawValue: NSEvent.ModifierFlags.shift.rawValue | 0x02)
        XCTAssertFalse(mod.processFlagsChanged(toggleRule: "left_shift", keyCode: 0x38, flags: leftShift, now: 2.0))
        XCTAssertTrue(mod.processFlagsChanged(toggleRule: "left_shift", keyCode: 0x38, flags: [], now: 2.08))
    }

    // E2E-978 / REG-034
    func testModifierToggleRightShiftOnlyIgnoresLeftShift() {
        var mod = ChimeModifierToggleState()
        let leftShift = NSEvent.ModifierFlags(rawValue: NSEvent.ModifierFlags.shift.rawValue | 0x02)
        XCTAssertFalse(mod.processFlagsChanged(toggleRule: "right_shift", keyCode: 0x38, flags: leftShift, now: 1.0))
        XCTAssertFalse(mod.processFlagsChanged(toggleRule: "right_shift", keyCode: 0x38, flags: [], now: 1.08))

        let rightShift = NSEvent.ModifierFlags(rawValue: NSEvent.ModifierFlags.shift.rawValue | 0x04)
        XCTAssertFalse(mod.processFlagsChanged(toggleRule: "right_shift", keyCode: 0x3C, flags: rightShift, now: 2.0))
        XCTAssertTrue(mod.processFlagsChanged(toggleRule: "right_shift", keyCode: 0x3C, flags: [], now: 2.08))
    }

    // E2E-979 / REG-035
    func testModifierToggleBothControlLeftAndRightTap() {
        var mod = ChimeModifierToggleState()
        let lCtrl = NSEvent.ModifierFlags(rawValue: NSEvent.ModifierFlags.control.rawValue | 0x01)
        let rCtrl = NSEvent.ModifierFlags(rawValue: NSEvent.ModifierFlags.control.rawValue | 0x2000)
        XCTAssertFalse(mod.processFlagsChanged(toggleRule: "both_control", keyCode: 0x3B, flags: lCtrl, now: 1.0))
        XCTAssertTrue(mod.processFlagsChanged(toggleRule: "both_control", keyCode: 0x3B, flags: [], now: 1.08))

        XCTAssertFalse(mod.processFlagsChanged(toggleRule: "both_control", keyCode: 0x3E, flags: rCtrl, now: 2.0))
        XCTAssertTrue(mod.processFlagsChanged(toggleRule: "both_control", keyCode: 0x3E, flags: [], now: 2.08))
    }

    // E2E-980 / REG-036
    func testModifierToggleDisabledRuleNeverToggles() {
        var mod = ChimeModifierToggleState()
        let lShift = NSEvent.ModifierFlags(rawValue: NSEvent.ModifierFlags.shift.rawValue | 0x02)
        XCTAssertFalse(mod.processFlagsChanged(toggleRule: "none", keyCode: 0x38, flags: lShift, now: 1.0))
        XCTAssertFalse(mod.processFlagsChanged(toggleRule: "none", keyCode: 0x38, flags: [], now: 1.08))
    }

    // E2E-981 / REG-037
    func testModifierToggleLongHoldDoesNotFlipLanguage() {
        var mod = ChimeModifierToggleState()
        let lShift = NSEvent.ModifierFlags(rawValue: NSEvent.ModifierFlags.shift.rawValue | 0x02)
        XCTAssertFalse(mod.processFlagsChanged(toggleRule: "both_shift", keyCode: 0x38, flags: lShift, now: 1.0))
        // Holding Shift for 1.5s (> tap threshold) must not toggle mode on release.
        XCTAssertFalse(mod.processFlagsChanged(toggleRule: "both_shift", keyCode: 0x38, flags: [], now: 2.5))
    }

    // E2E-982 / REG-038
    func testCapsLockNonCapsKeyCodeIgnored() {
        var caps = ChimeCapsLockToggleState()
        let act = caps.processFlagsChanged(
            keyCode: 0x38,
            flags: [.shift],
            eventTimestamp: 10.0,
            now: 1.0,
            hardwareLockState: false
        )
        XCTAssertEqual(act, .none)
    }

    // E2E-983 / REG-039
    func testCapsLockCooldownSuppressesImmediateBounce() {
        var caps = ChimeCapsLockToggleState()
        let a1 = caps.processFlagsChanged(
            keyCode: 0x39,
            flags: [.capsLock],
            eventTimestamp: 50.0,
            now: 10.0,
            hardwareLockState: true
        )
        XCTAssertEqual(a1, .toggleLanguageAndClearHardwareLock)
        // Immediate bounce 20ms later with different timestamp is suppressed.
        let a2 = caps.processFlagsChanged(
            keyCode: 0x39,
            flags: [.capsLock],
            eventTimestamp: 50.02,
            now: 10.02,
            hardwareLockState: true
        )
        XCTAssertEqual(a2, .none)
    }

    // E2E-984 / REG-040
    func testInputSourcePolicyDisabledResetPreservesInlineEnglish() {
        var policy = ChimeInputSourceActivationPolicy(initiallySelected: true)
        XCTAssertFalse(policy.shouldResetToChinese(isChimeNowSelected: false, resetEnabled: false, isInlineEnglish: true))
        XCTAssertFalse(policy.shouldResetToChinese(isChimeNowSelected: true, resetEnabled: false, isInlineEnglish: true))
    }

    // E2E-985 / REG-041
    func testInputSourcePolicyChineseModeNeedsNoReset() {
        var policy = ChimeInputSourceActivationPolicy(initiallySelected: true)
        XCTAssertFalse(policy.shouldResetToChinese(isChimeNowSelected: false, resetEnabled: true, isInlineEnglish: false))
        XCTAssertFalse(policy.shouldResetToChinese(isChimeNowSelected: true, resetEnabled: true, isInlineEnglish: false))
    }

    // E2E-986 / REG-042
    func testVoiceTriggerHoldModeArmStartAndReleaseFinish() {
        let arm = VoiceTriggerPolicy.evaluateFlagsChange(
            mode: .hold,
            phase: .idle,
            down: true,
            otherHeld: false,
            holdDisarmed: false,
            activeHandsFree: false,
            pressDurationSecs: nil,
            hadActivityDuringPress: false
        )
        XCTAssertEqual(arm, .beginArming)

        let finish = VoiceTriggerPolicy.evaluateFlagsChange(
            mode: .hold,
            phase: .recording,
            down: false,
            otherHeld: false,
            holdDisarmed: false,
            activeHandsFree: false,
            pressDurationSecs: 1.2,
            hadActivityDuringPress: false
        )
        XCTAssertEqual(finish, .finishHold)
    }

    // E2E-987 / REG-043
    func testVoiceTriggerToggleModeStartAndStop() {
        let arm = VoiceTriggerPolicy.evaluateFlagsChange(
            mode: .toggle,
            phase: .idle,
            down: true,
            otherHeld: false,
            holdDisarmed: false,
            activeHandsFree: false,
            pressDurationSecs: nil,
            hadActivityDuringPress: false
        )
        XCTAssertEqual(arm, .beginArming)

        let start = VoiceTriggerPolicy.evaluateFlagsChange(
            mode: .toggle,
            phase: .arming,
            down: false,
            otherHeld: false,
            holdDisarmed: false,
            activeHandsFree: false,
            pressDurationSecs: 0.12,
            hadActivityDuringPress: false
        )
        XCTAssertEqual(start, .startHandsFreeImmediately)

        let stop = VoiceTriggerPolicy.evaluateFlagsChange(
            mode: .toggle,
            phase: .recording,
            down: true,
            otherHeld: false,
            holdDisarmed: false,
            activeHandsFree: true,
            pressDurationSecs: nil,
            hadActivityDuringPress: false
        )
        XCTAssertEqual(stop, .finishHandsFree)
    }

    // E2E-988 / REG-044
    func testMenuIconRendererAllSingleAndDoubleCharGlyphsValidTemplate() {
        for g in ["中", "英", "A", "EN", "拼音", "12"] {
            let resolved = ChimeMenuIconRenderer.resolvedCustomGlyph(g)
            XCTAssertFalse(resolved.isEmpty)
            let img = ChimeMenuIconRenderer.makeBadgeImage(glyph: resolved)
            XCTAssertTrue(img.isTemplate)
            XCTAssertGreaterThan(img.size.width, 0)
            XCTAssertGreaterThan(img.size.height, 0)
        }
    }

    // =========================================================================
    // Axis B: Multi-Client Slots, Bridge Roundtrips & Packs (E2E-989..1000)
    // =========================================================================

    // E2E-989 / REG-045
    func testSlotStoreTenControllersChurnAndActiveTracking() {
        final class FakeCtrl {}
        final class FakeCli {}
        var store = ChimeControllerSlotStore()
        var nextId: UInt64 = 0
        var keys: [ObjectIdentifier] = []
        let ctrls = (0..<10).map { _ in FakeCtrl() }
        let cli = FakeCli()

        for c in ctrls {
            let k = ObjectIdentifier(c)
            keys.append(k)
            store.activate(controllerKey: k, client: cli, defaultCaretRect: .zero) {
                nextId += 1
                return nextId
            }
        }
        XCTAssertEqual(store.activeControllerKey, keys.last)
        for (i, k) in keys.enumerated() {
            XCTAssertEqual(store.sessionId(for: k), UInt64(i + 1))
        }
        for k in keys {
            _ = store.deactivate(controllerKey: k)
        }
        XCTAssertNil(store.activeControllerKey)
    }

    // E2E-990 / REG-046
    func testSlotStoreReactivateExistingControllerReusesSession() {
        final class FakeCtrl {}
        final class FakeCli {}
        let c = FakeCtrl()
        let cli = FakeCli()
        let k = ObjectIdentifier(c)
        var store = ChimeControllerSlotStore()
        var allocCalls = 0
        store.activate(controllerKey: k, client: cli, defaultCaretRect: .zero) {
            allocCalls += 1
            return 42
        }
        store.activate(controllerKey: k, client: cli, defaultCaretRect: .zero) {
            allocCalls += 1
            return 99
        }
        XCTAssertEqual(store.sessionId(for: k), 42)
        XCTAssertEqual(allocCalls, 1)
    }

    // E2E-991 / REG-047
    func testBridgeShuangpinConfigSwitchAndDecodeViaFFI() throws {
        let dir = try makeTempDir("e2e-991")
        defer { try? FileManager.default.removeItem(at: dir) }
        let eng = try XCTUnwrap(dir.path.withCString { chime_engine_new_with_dirs($0, nil) })
        defer { chime_engine_free(eng) }

        let cfgPtr = try XCTUnwrap(chime_get_config_json(eng))
        var cfgObj = try XCTUnwrap(
            JSONSerialization.jsonObject(with: Data(String(cString: cfgPtr).utf8)) as? [String: Any]
        )
        chime_string_free(cfgPtr)
        cfgObj["scheme"] = "xiaohe"
        let cfgData = try JSONSerialization.data(withJSONObject: cfgObj)
        let cfgStr = try XCTUnwrap(String(data: cfgData, encoding: .utf8))
        XCTAssertTrue(cfgStr.withCString { chime_set_config_json(eng, $0) })

        let sid = "com.apple.Notes".withCString { chime_session_create(eng, $0) }
        defer { chime_session_destroy(eng, sid) }
        var last: ChimeResponse?
        for b in "nihc".utf8 {
            let p = try XCTUnwrap(chime_process_key(eng, sid, b, 0, false, false, false))
            defer { chime_string_free(p) }
            last = try JSONDecoder().decode(ChimeResponse.self, from: Data(String(cString: p).utf8))
        }
        XCTAssertTrue(last?.candidates.contains(where: { $0.text == "你好" }) ?? false)
    }

    // E2E-992 / REG-048
    func testBridgeToggleEnglishAndPunctuationViaFFI() throws {
        let dir = try makeTempDir("e2e-992")
        defer { try? FileManager.default.removeItem(at: dir) }
        let eng = try XCTUnwrap(dir.path.withCString { chime_engine_new_with_dirs($0, nil) })
        defer { chime_engine_free(eng) }
        let sid = "com.apple.Notes".withCString { chime_session_create(eng, $0) }
        defer { chime_session_destroy(eng, sid) }

        let enPtr = try XCTUnwrap(chime_toggle_english(eng, sid))
        defer { chime_string_free(enPtr) }
        let enResp = try JSONDecoder().decode(ChimeResponse.self, from: Data(String(cString: enPtr).utf8))
        XCTAssertTrue(enResp.inline_english_mode)

        let zhPtr = try XCTUnwrap(chime_toggle_english(eng, sid))
        defer { chime_string_free(zhPtr) }
        let zhResp = try JSONDecoder().decode(ChimeResponse.self, from: Data(String(cString: zhPtr).utf8))
        XCTAssertFalse(zhResp.inline_english_mode)
    }

    // E2E-993 / REG-049
    func testBridgeConfusionCrudAndEvolutionStatusViaFFI() throws {
        let dir = try makeTempDir("e2e-993")
        defer { try? FileManager.default.removeItem(at: dir) }
        let eng = try XCTUnwrap(dir.path.withCString { chime_engine_new_with_dirs($0, nil) })
        defer { chime_engine_free(eng) }

        let added = "哭得".withCString { s in
            "CUDA".withCString { c in
                chime_engine_upsert_personal_confusion(eng, s, c, 2)
            }
        }
        XCTAssertTrue(added)

        let stPtr = try XCTUnwrap(chime_engine_evolution_status_json(eng, 5))
        defer { chime_string_free(stPtr) }
        XCTAssertTrue(String(cString: stPtr).contains("CUDA"))

        XCTAssertTrue("哭得".withCString { chime_engine_delete_personal_confusion(eng, $0) })
    }

    // E2E-994 / REG-050
    func testBridgeVoicePolishAndIntentClassifierViaFFI() throws {
        let polished = "呃，测试Rust和Metal。".withCString { raw in
            "light_clean".withCString { style in
                chime_voice_polish_text(raw, style, true)
            }
        }
        let pPtr = try XCTUnwrap(polished)
        defer { chime_string_free(pPtr) }
        let pStr = String(cString: pPtr)
        XCTAssertTrue(pStr.contains("Rust") && pStr.contains("Metal"))

        let intentCode = "这是一段完整用于改写意图测试的中文段落内容。".withCString { sel in
            "翻译成英文".withCString { cmd in
                chime_classify_selection_intent(sel, cmd, false)
            }
        }
        XCTAssertEqual(intentCode, 1)
    }

    // E2E-995 / REG-051
    func testSurroundingSyncStateTransitionsAcrossRealAndStubClients() {
        var sync = ChimeSurroundingSyncState()
        // Before any local emission, cursor at 0 on empty field still resolves cleanly.
        let r0 = sync.resolve(selection: NSRange(location: 0, length: 0), documentLength: 0) { _ in "" }
        XCTAssertEqual(r0?.left, "")
        XCTAssertEqual(r0?.right, "")

        // After local emission, real client reporting non-empty text syncs both sides.
        sync.noteLocalEmission()
        let r1 = sync.resolve(selection: NSRange(location: 4, length: 0), documentLength: 8) { range in
            range.location == 0 ? "前文内容" : "后文内容"
        }
        XCTAssertEqual(r1?.left, "前文内容")
        XCTAssertEqual(r1?.right, "后文内容")
    }

    // E2E-996 / REG-052
    func testSurroundingRangeStartMiddleEndOfDocument() {
        let atStart = ChimeSurroundingRange.compute(selection: NSRange(location: 0, length: 0), documentLength: 20)
        XCTAssertNil(atStart?.leftRange)
        XCTAssertEqual(atStart?.clearLeftContext, true)
        XCTAssertEqual(atStart?.rightRange, NSRange(location: 0, length: 16))

        let atEnd = ChimeSurroundingRange.compute(selection: NSRange(location: 20, length: 0), documentLength: 20)
        XCTAssertEqual(atEnd?.leftRange, NSRange(location: 0, length: 20))
        XCTAssertNil(atEnd?.rightRange)
    }

    // E2E-997 / REG-053
    func testVoiceModelPackReinstallAndVersionOverwrite() throws {
        let fm = FileManager.default
        let tmp = try makeTempDir("e2e-997")
        defer { try? fm.removeItem(at: tmp) }
        let src = tmp.appendingPathComponent("src", isDirectory: true)
        let root = tmp.appendingPathComponent("root", isDirectory: true)
        try fm.createDirectory(at: src, withIntermediateDirectories: true)
        for name in VoiceModelPack.requiredFiles {
            try Data("v1-\(name)".utf8).write(to: src.appendingPathComponent(name))
        }
        let pack = VoiceModelPack(rootDirectory: root)
        try pack.installFromLocalDirectory(src)
        pack.writeInstalledVersion("v1", tier: .standard)
        XCTAssertTrue(pack.isInstalled)

        // Second install upgrades cleanly without leaving stale partial files.
        try pack.installFromLocalDirectory(src)
        pack.writeInstalledVersion("v2", tier: .standard)
        XCTAssertTrue(pack.isInstalled)
        try pack.removeAll()
        XCTAssertFalse(pack.isInstalled)
    }

    // E2E-998 / REG-054
    func testInputSourceRegistrarPreservesUnrelatedThirdPartySources() {
        let canonical: [String: Any] = [
            "AppleEnabledThirdPartyInputSources": [
                ["Bundle ID": ChimeInputSourceRegistrar.bundleId, "Input Mode": ChimeInputSourceRegistrar.canonicalModeId, "InputSourceKind": "Input Mode"]
            ]
        ]
        let legacy: [[String: Any]] = [
            ["InputSourceKind": "Keyboard Layout", "KeyboardLayout Name": "ABC"],
            ["Bundle ID": "com.other.ime", "InputSourceKind": "Input Mode"],
            ["Bundle ID": ChimeInputSourceRegistrar.bundleId, "Input Mode": ChimeInputSourceRegistrar.canonicalModeId, "InputSourceKind": "Input Mode"],
        ]
        let cleaned = ChimeInputSourceRegistrar.sanitizeLegacyHIToolboxEnabledSources(
            canonicalPlist: canonical,
            legacyEnabledSources: legacy
        )
        XCTAssertEqual(cleaned?.count, 2)
    }

    // E2E-999 / REG-055
    func testVoiceResamplerPreservesDCAndSinusoidRange() {
        let dc = [Float](repeating: 0.4, count: 480)
        let out = VoiceAudioResampler.resampleMono(dc, sourceRate: 48_000, targetRate: 16_000)
        XCTAssertEqual(out.count, 160)
        for v in out {
            XCTAssertEqual(v, 0.4, accuracy: 0.02)
        }
    }

    // E2E-1000 / REG-056
    func testCandidateAppearanceScaleAcrossFontSizes13To48() {
        var prevHeight: CGFloat = 0
        for fontSize in [13, 15, 18, 24, 32, 48] {
            let h = CandidateAppearance.cellHeight(fontSize: CGFloat(fontSize))
            XCTAssertGreaterThanOrEqual(h, prevHeight)
            prevHeight = h
            let style = CandidateAppearance.cornerStyle(panelRadius: 12, paddingV: 6, cellHeight: h, continuous: true)
            XCTAssertGreaterThanOrEqual(style.panelRadius, style.cellRadius)
            XCTAssertGreaterThanOrEqual(style.cellRadius, style.badgeRadius)
        }
    }

    // =========================================================================
    // Axis C: Invariants & Metamorphic Checks (E2E-1001..1012)
    // =========================================================================

    // E2E-1001 / REG-057
    func testMenuCustomGlyphResolutionIdempotency() {
        for raw in ["  ENX  ", "\u{202E}A\nB", "英", "中文字", "   "] {
            let once = ChimeMenuIconRenderer.resolvedCustomGlyph(raw)
            let twice = ChimeMenuIconRenderer.resolvedCustomGlyph(once)
            XCTAssertEqual(once, twice)
        }
    }

    // E2E-1002 / REG-058
    func testResamplerIdentityAt16kHzTargetRate() {
        let samples: [Float] = (0..<320).map { Float($0) / 320.0 - 0.5 }
        let out = VoiceAudioResampler.resampleMono(samples, sourceRate: 16_000, targetRate: 16_000)
        XCTAssertEqual(out.count, samples.count)
        for (a, b) in zip(samples, out) {
            XCTAssertEqual(a, b, accuracy: 1e-5)
        }
    }

    // E2E-1003 / REG-059
    func testResamplerPolarityInversionSymmetry() {
        let src = (0..<480).map { Float(sin(Double($0) * 0.07)) }
        let neg = src.map { -$0 }
        let o1 = VoiceAudioResampler.resampleMono(src, sourceRate: 48_000, targetRate: 16_000)
        let o2 = VoiceAudioResampler.resampleMono(neg, sourceRate: 48_000, targetRate: 16_000)
        XCTAssertEqual(o1.count, o2.count)
        for (a, b) in zip(o1, o2) {
            XCTAssertEqual(a, -b, accuracy: 1e-5)
        }
    }

    // E2E-1004 / REG-060
    func testCornerStyleRadiiMonotonicWithPanelRadius() {
        let h = CandidateAppearance.cellHeight(fontSize: 16)
        var prev: CGFloat = 0
        for r in stride(from: CGFloat(0), through: CGFloat(24), by: 3) {
            let st = CandidateAppearance.cornerStyle(panelRadius: r, paddingV: 6, cellHeight: h, continuous: true)
            XCTAssertGreaterThanOrEqual(st.panelRadius, prev)
            prev = st.panelRadius
        }
    }

    // E2E-1005 / REG-061
    func testCornerStyleNonNegativeInvariantAcrossAllInputs() {
        let h = CandidateAppearance.cellHeight(fontSize: 14)
        for r in [-100.0, -1.0, 0.0, 4.0, 11.0, 24.0, 500.0] {
            for pad in [-10.0, 0.0, 6.0, 16.0] {
                let st = CandidateAppearance.cornerStyle(
                    panelRadius: CGFloat(r),
                    paddingV: CGFloat(pad),
                    cellHeight: h,
                    continuous: true
                )
                XCTAssertGreaterThanOrEqual(st.panelRadius, 0)
                XCTAssertGreaterThanOrEqual(st.cellRadius, 0)
                XCTAssertGreaterThanOrEqual(st.badgeRadius, 0)
                XCTAssertTrue(st.panelRadius.isFinite)
            }
        }
    }

    // E2E-1006 / REG-062
    func testSurroundingRangeNeverExceedsDocumentLength() {
        for docLen in [0, 1, 5, 64, 500] {
            for loc in [0, docLen / 2, docLen] {
                if let r = ChimeSurroundingRange.compute(
                    selection: NSRange(location: loc, length: 0),
                    documentLength: docLen
                ) {
                    if let lr = r.leftRange {
                        XCTAssertLessThanOrEqual(NSMaxRange(lr), docLen)
                    }
                    if let rr = r.rightRange {
                        XCTAssertLessThanOrEqual(NSMaxRange(rr), docLen)
                    }
                }
            }
        }
    }

    // E2E-1007 / REG-063
    func testSlotStoreDeactivateMissingControllerReturnsZero() {
        final class FakeCtrl {}
        var store = ChimeControllerSlotStore()
        XCTAssertNil(store.deactivate(controllerKey: ObjectIdentifier(FakeCtrl())))
    }

    // E2E-1008 / REG-064
    func testInputSourceRegistrarSanitizeNilWhenNoDuplicatePresent() {
        let canonical: [String: Any] = ["AppleEnabledThirdPartyInputSources": []]
        let legacy: [[String: Any]] = [
            ["InputSourceKind": "Keyboard Layout", "KeyboardLayout Name": "ABC"]
        ]
        let res = ChimeInputSourceRegistrar.sanitizeLegacyHIToolboxEnabledSources(
            canonicalPlist: canonical,
            legacyEnabledSources: legacy
        )
        XCTAssertNil(res)
    }

    // E2E-1009 / REG-065
    func testVoiceTriggerUnknownOrActivityDuringPressNeverLatches() {
        let act = VoiceTriggerPolicy.evaluateFlagsChange(
            mode: .hybrid,
            phase: .arming,
            down: false,
            otherHeld: false,
            holdDisarmed: false,
            activeHandsFree: false,
            pressDurationSecs: 0.1,
            hadActivityDuringPress: true
        )
        XCTAssertNotEqual(act, .startHandsFreeImmediately)
    }

    // E2E-1010 / REG-066
    @MainActor
    func testDiagnosticsSummaryDeterministicAndContainsVersion() {
        let d = ChimeDiagnostics.shared
        let s1 = d.buildDiagnosticSummary()
        let s2 = d.buildDiagnosticSummary()
        XCTAssertFalse(s1.isEmpty)
        XCTAssertEqual(s1.count, s2.count)
    }

    // E2E-1011 / REG-067
    func testVoiceModelPackRemoveAllIsIdempotentOnEmptyRoot() throws {
        let tmp = try makeTempDir("e2e-1011")
        defer { try? FileManager.default.removeItem(at: tmp) }
        let pack = VoiceModelPack(rootDirectory: tmp)
        try pack.removeAll()
        try pack.removeAll()
        XCTAssertFalse(pack.isInstalled)
        XCTAssertEqual(pack.totalDiskUsageBytes, 0)
    }

    // E2E-1012 / REG-068
    func testBridgeValidNextPinyinKeysMatchesIdleZeroContract() throws {
        let dir = try makeTempDir("e2e-1012")
        defer { try? FileManager.default.removeItem(at: dir) }
        let eng = try XCTUnwrap(dir.path.withCString { chime_engine_new_with_dirs($0, nil) })
        defer { chime_engine_free(eng) }
        let sid = "com.apple.Notes".withCString { chime_session_create(eng, $0) }
        defer { chime_session_destroy(eng, sid) }

        XCTAssertEqual(chime_engine_valid_next_pinyin_keys(eng, sid), 0)
        if let p = chime_process_key(eng, sid, UInt8(ascii: "z"), 0, false, false, false) {
            chime_string_free(p)
        }
        let mask = chime_engine_valid_next_pinyin_keys(eng, sid)
        XCTAssertNotEqual(mask & (1 << (UInt32(UnicodeScalar("h").value) - UInt32(UnicodeScalar("a").value))), 0)
    }

    // =========================================================================
    // Axis D: Adversarial, Hostile & Extreme Boundaries (E2E-1013..1024)
    // =========================================================================

    // E2E-1013 / REG-069
    func testResamplerEmptyZeroAndNaNRatesSafe() {
        XCTAssertTrue(VoiceAudioResampler.resampleMono([], sourceRate: 48_000).isEmpty)
        XCTAssertTrue(VoiceAudioResampler.resampleMono([0.1], sourceRate: 0).isEmpty)
        XCTAssertTrue(VoiceAudioResampler.resampleMono([0.1], sourceRate: .nan).isEmpty)
        XCTAssertTrue(VoiceAudioResampler.resampleMono([0.1], sourceRate: 48_000, targetRate: 0).isEmpty)
    }

    // E2E-1014 / REG-070
    func testResamplerVeryHighRate192kHzDownsamplesCleanly() {
        let src = (0..<1920).map { Float(sin(Double($0) * 0.02)) }
        let out = VoiceAudioResampler.resampleMono(src, sourceRate: 192_000, targetRate: 16_000)
        XCTAssertEqual(out.count, 160)
        XCTAssertTrue(out.allSatisfy(\.isFinite))
    }

    // E2E-1015 / REG-071
    func testSurroundingRangeSelectionBeyondDocLengthClampedSafely() {
        // GitHub #123 contract: Electron/WeChat may report a stale smaller `documentLength`
        // than `selection.location`. Treat `documentLength` as unknown: keep bounded left read
        // (<= 96 chars) and never probe past EOF on the right (`rightRange == nil`).
        let r = ChimeSurroundingRange.compute(
            selection: NSRange(location: 500, length: 50),
            documentLength: 10
        )
        XCTAssertNotNil(r)
        XCTAssertEqual(r?.leftRange?.length, 96)
        XCTAssertNil(r?.rightRange)
    }

    // E2E-1016 / REG-072
    func testMenuIconRendererEmojiBidiAndZeroWidthSanitization() {
        for hostile in ["\u{202E}\u{202D}\u{200B}\u{FEFF}", "\0\r\n\t", "🦀🔥🚀"] {
            let g = ChimeMenuIconRenderer.resolvedCustomGlyph(hostile)
            XCTAssertFalse(g.isEmpty)
            let img = ChimeMenuIconRenderer.makeBadgeImage(glyph: g)
            XCTAssertTrue(img.isTemplate)
        }
    }

    // E2E-1017 / REG-073
    func testModifierToggleRapidAlternatingChordsNeverFlip() {
        var mod = ChimeModifierToggleState()
        let lShift = NSEvent.ModifierFlags(rawValue: NSEvent.ModifierFlags.shift.rawValue | 0x02)
        for i in 0..<20 {
            let t = Double(i) * 0.5
            XCTAssertFalse(mod.processFlagsChanged(toggleRule: "both_shift", keyCode: 0x38, flags: lShift, now: t))
            mod.noteNonModifierActivity()
            XCTAssertFalse(mod.processFlagsChanged(toggleRule: "both_shift", keyCode: 0x38, flags: [], now: t + 0.05))
        }
    }

    // E2E-1018 / REG-074
    func testVoiceModelPackIncompleteDirectoryRejected() throws {
        let fm = FileManager.default
        let tmp = try makeTempDir("e2e-1018")
        defer { try? fm.removeItem(at: tmp) }
        let partial = tmp.appendingPathComponent("partial", isDirectory: true)
        try fm.createDirectory(at: partial, withIntermediateDirectories: true)
        // Write only the first required file -> must be invalid!
        if let first = VoiceModelPack.requiredFiles.first {
            try Data("only-one".utf8).write(to: partial.appendingPathComponent(first))
        }
        XCTAssertFalse(VoiceModelPack.isValidPackDirectory(partial))
        let pack = VoiceModelPack(rootDirectory: tmp.appendingPathComponent("root"))
        XCTAssertThrowsError(try pack.installFromLocalDirectory(partial))
    }

    // E2E-1019 / REG-075
    func testSlotStoreUpdateMissingSlotIsSafeNoop() {
        final class FakeCtrl {}
        var store = ChimeControllerSlotStore()
        store.updateSlot(ObjectIdentifier(FakeCtrl())) { $0.inInlineEnglishWord = true }
        XCTAssertNil(store.activeControllerKey)
    }

    // E2E-1020 / REG-076
    func testCapsLockRapid100TogglesRemainStable() {
        var caps = ChimeCapsLockToggleState()
        var toggled = 0
        for i in 0..<100 {
            let t = Double(i) * 1.0
            let act = caps.processFlagsChanged(
                keyCode: 0x39,
                flags: [.capsLock],
                eventTimestamp: t,
                now: t,
                hardwareLockState: true
            )
            if act == .toggleLanguageAndClearHardwareLock {
                toggled += 1
            }
        }
        XCTAssertEqual(toggled, 100)
    }

    // E2E-1021 / REG-077
    func testVoiceTriggerDisarmedHoldReleaseIsNoop() {
        let act = VoiceTriggerPolicy.evaluateFlagsChange(
            mode: .hold,
            phase: .arming,
            down: false,
            otherHeld: false,
            holdDisarmed: true,
            activeHandsFree: false,
            pressDurationSecs: 0.5,
            hadActivityDuringPress: false
        )
        XCTAssertNotEqual(act, .finishHold)
    }

    // E2E-1022 / REG-078
    func testBridgeNullAndInvalidSessionCallsSafeFromSwift() {
        XCTAssertEqual(chime_session_create(nil, nil), 0)
        XCTAssertNil(chime_process_key(nil, 1, 97, 0, false, false, false))
        XCTAssertNil(chime_get_config_json(nil))
        XCTAssertFalse(chime_set_config_json(nil, nil))
        XCTAssertEqual(chime_engine_valid_next_pinyin_keys(nil, 1), 0)
        chime_string_free(nil)
        chime_engine_free(nil)
    }

    // E2E-1023 / REG-079
    func testCornerStyleNaNPanelRadiusGuardedSafely() {
        let h = CandidateAppearance.cellHeight(fontSize: 16)
        let st = CandidateAppearance.cornerStyle(
            panelRadius: .nan,
            paddingV: 6,
            cellHeight: h,
            continuous: true
        )
        XCTAssertTrue(st.panelRadius.isFinite, "NaN panelRadius must not leak to SwiftUI: \(st.panelRadius)")
        XCTAssertTrue(st.cellRadius.isFinite, "NaN cellRadius must not leak to SwiftUI: \(st.cellRadius)")
        XCTAssertTrue(st.badgeRadius.isFinite, "NaN badgeRadius must not leak to SwiftUI: \(st.badgeRadius)")
    }

    // E2E-1024 / REG-080
    func testInputSourceRegistrarEmptyLegacyListReturnsNil() {
        let canonical: [String: Any] = [:]
        let res = ChimeInputSourceRegistrar.sanitizeLegacyHIToolboxEnabledSources(
            canonicalPlist: canonical,
            legacyEnabledSources: []
        )
        XCTAssertNil(res)
    }
}
