import AppKit
import AVFoundation
import SwiftUI
import UniformTypeIdentifiers

/// Native macOS SwiftUI 4-Tab Preferences Window controller for Chime IME (aligned with Sogou &
/// Doubao usability conventions, with integrated zero-telemetry updater and `.imepack` store).
@MainActor
public final class ChimeSettingsWindowController {
    public static let shared = ChimeSettingsWindowController()

    private var window: NSWindow?

    private init() {}

    public func showWindow() {
        if let existing = window {
            existing.makeKeyAndOrderFront(nil)
            NSApp.activate(ignoringOtherApps: true)
            return
        }

        let hosting = NSHostingController(rootView: ChimeSettingsView())
        let win = NSWindow(
            contentRect: NSRect(x: 0, y: 0, width: 680, height: 740),
            styleMask: [.titled, .closable, .miniaturizable, .resizable],
            backing: .buffered,
            defer: false
        )
        win.title = "Chime 输入法偏好设置"
        win.contentViewController = hosting
        win.minSize = NSSize(width: 660, height: 700)
        win.setContentSize(NSSize(width: 680, height: 740))
        win.center()
        win.isReleasedWhenClosed = false
        win.makeKeyAndOrderFront(nil)
        NSApp.activate(ignoringOtherApps: true)
        self.window = win
    }

    @discardableResult
    public func presentImportOpenPanel() -> (fileName: String, count: Int64)? {
        let panel = NSOpenPanel()
        panel.title = "导入词库 (.scel / .bdict / .dict.yaml / .tsv / .txt / .chimesync) 或扩展卡带 (.imepack / .zip)"
        panel.canChooseFiles = true
        panel.canChooseDirectories = true
        panel.allowsMultipleSelection = false
        NSApp.activate(ignoringOtherApps: true)
        if panel.runModal() == .OK, let url = panel.url {
            let count = ChimeEngineBridge.shared.importAsset(url: url)
            return (url.lastPathComponent, count)
        }
        return nil
    }

    /// Creates (if absent) and opens `~/Library/Application Support/Chime/variants.tsv` in the
    /// default text editor so users can add, override, or disable variant normalization rules.
    public func openCustomVariantsTable() -> URL? {
        guard let appSupport = FileManager.default
            .urls(for: .applicationSupportDirectory, in: .userDomainMask)
            .first?
            .appendingPathComponent("Chime", isDirectory: true)
        else {
            return nil
        }
        try? FileManager.default.createDirectory(at: appSupport, withIntermediateDirectories: true)
        let fileURL = appSupport.appendingPathComponent("variants.tsv")
        if !FileManager.default.fileExists(atPath: fileURL.path) {
            let template = """
            # Chime 自定义异形词规范表（UTF-8，每行一条：非规范词<Tab>规范词）
            # 修改保存后，在偏好设置点击「热重载配置与模型」立即生效。
            # 如需禁用某条内置规则，将词映射到自身即可，例如：
            # 部份\t部份
            # 如需新增个人规范规则，例如：
            # 登陆系统\t登录系统
            """
            try? template.write(to: fileURL, atomically: true, encoding: .utf8)
        }
        NSWorkspace.shared.open(fileURL)
        return fileURL
    }

    public func presentTier2ModelFolderPanel() -> String? {
        let panel = NSOpenPanel()
        panel.title = "选择本地 MLX 4-bit Qwen3-Base 模型目录（含 config.json / vocab.json / merges.txt）"
        panel.canChooseFiles = false
        panel.canChooseDirectories = true
        panel.allowsMultipleSelection = false
        NSApp.activate(ignoringOtherApps: true)
        if panel.runModal() == .OK, let url = panel.url {
            return url.path
        }
        return nil
    }
}

enum SettingsTab: String, CaseIterable, Identifiable {
    case general = "常规与按键"
    case appearance = "排版与外观"
    case fuzzy = "模糊音"
    case lexicon = "词库与 AI"
    case voice = "语音输入"

    var id: String { rawValue }
}

struct ChimeSettingsView: View {
    @State var selectedTab: SettingsTab = .general
    @State var config: ChimeConfigDTO = ChimeEngineBridge.shared.getConfig() ?? .default
    @State var status: ChimeStatusDTO? = ChimeEngineBridge.shared.getStatus()
    @State var confirmClearHabits = false
    @State var confirmResetEvolution = false
    @State var confirmCleanVoiceOnDisable = false
    @State var confirmRemoveVoiceModel = false
    @State var selectedVoiceTier: VoiceModelTier = VoiceModelManager.shared.installedTier
    @State var syncStatusMessage: String?
    @State var importStatusMessage: String?
    @State var importStatusIsError = false
    @State var memoryReleaseNotice: String?
    @State var evolutionStatus: ChimeEvolutionStatusDTO = ChimeEngineBridge.shared.fetchEvolutionStatus()
    @State var isRunningEvolution = false
    @State var evolutionMessage: String?
    @State var diagnosticsCopied = false
    @State var newConfusionSlip = ""
    @State var newConfusionCanonical = ""
    @State var micStatus: AVAuthorizationStatus = AVCaptureDevice.authorizationStatus(for: .audio)
    @ObservedObject var updater = ChimeUpdateManager.shared
    @ObservedObject var voiceModels = VoiceModelManager.shared
    @ObservedObject var cloudSync = CloudSyncManager.shared
    @ObservedObject var rewriteManager = RewriteManager.shared

    var body: some View {
        VStack(spacing: 0) {
            Picker("", selection: $selectedTab) {
                ForEach(SettingsTab.allCases) { tab in
                    Text(tab.rawValue).tag(tab)
                }
            }
            .pickerStyle(.segmented)
            .labelsHidden()
            .frame(maxWidth: 520)
            .padding(.horizontal, 20)
            .padding(.vertical, 12)

            Divider()

            Group {
                switch selectedTab {
                case .general:
                    generalAndShortcutsTab
                case .appearance:
                    typographyAndAppearanceTab
                case .fuzzy:
                    fuzzyPinyinTab
                case .lexicon:
                    lexiconAndModelTab
                case .voice:
                    voiceInputTab
                }
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity)
        }
        .frame(minWidth: 660, idealWidth: 680, minHeight: 700, idealHeight: 740)
        .onAppear {
            status = ChimeEngineBridge.shared.getStatus()
            evolutionStatus = ChimeEngineBridge.shared.fetchEvolutionStatus()
            micStatus = AVCaptureDevice.authorizationStatus(for: .audio)
            voiceModels.refresh()
            updater.ensureManifestLoadedQuietly()
        }
        .onChange(of: config) { _, newValue in
            ChimeEngineBridge.shared.setConfig(newValue)
            status = ChimeEngineBridge.shared.getStatus()
        }
        .alert("确认清空已学习的个人习惯词频？", isPresented: $confirmClearHabits) {
            Button("清空", role: .destructive) {
                ChimeEngineBridge.shared.clearUserHabits()
                status = ChimeEngineBridge.shared.getStatus()
                evolutionStatus = ChimeEngineBridge.shared.fetchEvolutionStatus()
            }
            Button("取消", role: .cancel) {}
        } message: {
            Text("这将清除本地 SQLite 中记录的个人选词偏好与退格纠偏记录，静态核心词库与扩展模型包不受影响。")
        }
        .alert("确认重置全部个人夜间进化数据？", isPresented: $confirmResetEvolution) {
            Button("重置", role: .destructive) {
                ChimeEngineBridge.shared.resetPersonalization()
                evolutionStatus = ChimeEngineBridge.shared.fetchEvolutionStatus()
                status = ChimeEngineBridge.shared.getStatus()
                evolutionMessage = "已重置个人声学混淆图谱、重排头与个人 Micro-LoRA。"
            }
            Button("取消", role: .cancel) {}
        } message: {
            Text("将清空本地个人混淆映射、每日进化简报与 personal-daily.imepack，不影响基础打字习惯与官方模型。")
        }
    }

    private var generalAndShortcutsTab: some View {
        Form {
            Section("输入方案") {
                Picker("拼音方案", selection: $config.scheme) {
                    Text("全拼（支持超级简拼与自动纠错）").tag("full")
                    Text("小鹤双拼").tag("xiaohe")
                    Text("自然码双拼").tag("ziranma")
                    Text("微软双拼").tag("microsoft")
                }
                Toggle("全拼单字母出字（单按 d / w / h 出常用字）", isOn: $config.single_letter_shortcuts)
                    .help("仅全拼生效。候选按词库字频与你的选择排序；m / n 会优先出「吗 / 你」等常用字，而不是「呣 / 嗯」。")
            }

            Section("中英文切换习惯（对齐搜狗 / 豆包输入法）") {
                Picker("中英切换快捷键", selection: $config.english_toggle_key) {
                    Text("Shift（左 / 右 Shift 均可，默认推荐）").tag("both_shift")
                    Text("仅左 Shift").tag("left_shift")
                    Text("仅右 Shift").tag("right_shift")
                    Text("Control（左 / 右 Control 均可）").tag("both_control")
                    Text("仅左 Control").tag("left_control")
                    Text("仅右 Control").tag("right_control")
                    Text("Caps Lock 大写锁定键").tag("caps_lock")
                    Text("关闭内部快捷键（仅使用系统切换键）").tag("none")
                }
                if config.english_toggle_key == "caps_lock" {
                    Text("单按 Caps Lock 瞬切中英文并自动关闭大写锁定（自动解除系统按键延迟）；按 Shift + Caps Lock 开启真正的大写锁定。")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
                Picker("正在输入拼音时按 Shift", selection: $config.shift_commit_mode) {
                    Text("上屏已输入的英文字母，并切换至英文模式").tag("commit_and_toggle")
                    Text("仅上屏英文字母，保持中文输入状态").tag("commit_keep_chinese")
                }
                Toggle("从其他输入法切回 Chime 时默认恢复中文模式", isOn: $config.reset_to_chinese_on_activate)
                Toggle("中文模式下大写字母开头直接输入英文（如 Hello、MacBook）", isOn: $config.uppercase_triggers_english)
                Toggle("英文拼写自动纠错（支持中文混输与 En 英文模式，按退格键 ⌫ 一键撤回）", isOn: $config.english_auto_correct)
                Toggle("切换中英文或全半角标点时在光标旁显示状态浮窗（中 / 英）", isOn: $config.show_status_toast)
                Toggle("英文模式下在菜单栏显示状态图标", isOn: $config.show_menu_bar_en_badge)
                if config.show_menu_bar_en_badge {
                    Picker("菜单栏英文图标样式", selection: $config.menu_bar_en_icon) {
                        Text("方框「英」（对齐系统「中」图标）").tag("boxed_ying")
                        Text("经典 En 文字").tag("en_text")
                        Text("方框「A」").tag("boxed_a")
                        Text("自定义字符").tag("custom")
                    }
                    if config.menu_bar_en_icon == "custom" {
                        TextField(
                            "自定义图标文字（1–2 个字符）",
                            text: $config.menu_bar_en_custom_text,
                            prompt: Text("如：英 / A / En")
                        )
                    }
                }
            }

            Section("翻页与快速选词热键") {
                Grid(alignment: .leading, horizontalSpacing: 24, verticalSpacing: 8) {
                    GridRow {
                        Toggle("减号 / 等号（- / =）翻页", isOn: $config.minus_equal_paging)
                        Toggle("方括号（[ / ]）翻页", isOn: $config.bracket_paging)
                    }
                    GridRow {
                        Toggle("逗号 / 句号（, / .）翻页（多页时）", isOn: $config.comma_period_paging)
                        Toggle("分号 / 单引号（; / '）选第 2 / 3 词", isOn: $config.semicolon_apostrophe_select)
                    }
                }
            }

            Section("版本与自动更新（零遥测 · SHA-256 + Apple 公证校验）") {
                HStack {
                    Text("当前版本：v\(updater.currentVersion)")
                        .fontWeight(.medium)
                    Spacer()
                    if updater.isChecking || updater.isUpdatingApp {
                        ProgressView()
                            .controlSize(.small)
                    }
                    if let upd = updater.availableAppUpdate {
                        Button("立即升级至 v\(upd.version)") {
                            updater.installAvailableAppUpdate()
                        }
                        .buttonStyle(.borderedProminent)
                        .disabled(updater.isUpdatingApp)
                    } else {
                        Button("检查更新") {
                            updater.checkForUpdatesInteractive(openSettingsWindow: false)
                        }
                        .disabled(updater.isChecking || updater.isUpdatingApp)
                    }
                }
                Toggle("自动检查更新（每 24 小时仅只读拉取静态版本号，零设备指纹与按键上传）", isOn: $config.auto_check_updates)
                TextField(
                    "下载与更新代理（可选）",
                    text: $config.network_proxy,
                    prompt: Text("留空跟随系统代理，如 http://127.0.0.1:7890 或 socks5://127.0.0.1:1080")
                )
                if !config.network_proxy.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
                    && ChimeNetworkProxy.proxyDictionary(from: config.network_proxy) == nil
                {
                    Text("代理格式无效：请填写 http://host:port 或 socks5://host:port。")
                        .font(.caption)
                        .foregroundStyle(.orange)
                }
                if let frac = updater.downloadFraction, updater.isUpdatingApp {
                    ProgressView(value: frac)
                        .progressViewStyle(.linear)
                }
                if !updater.statusMessage.isEmpty {
                    Text(updater.statusMessage)
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
                Divider()
                HStack(spacing: 10) {
                    Text(diagnosticsCopied ? "已复制脱敏诊断信息（不含输入内容）" : "遇到特定软件兼容或识别问题？")
                        .font(.caption)
                        .foregroundStyle(diagnosticsCopied ? .green : .secondary)
                    Spacer()
                    Button("复制诊断信息") {
                        _ = ChimeDiagnostics.shared.copyDiagnosticsToPasteboard()
                        diagnosticsCopied = true
                    }
                    Button("反馈问题 (GitHub)") {
                        ChimeDiagnostics.shared.openFeedbackPage()
                    }
                }
            }
        }
        .formStyle(.grouped)
    }

    private var typographyAndAppearanceTab: some View {
        Form {
            Section("智能排版与标点") {
                Toggle("中英文与数字前后自动插入半角空格（如：我有 100 个、使用 Rust 开发）", isOn: $config.pangu_spacing)
                Toggle("中文状态下使用全角标点（自动豁免 3.14 小数点与 12:30 时间冒号，Ctrl+. 快速切换）", isOn: $config.chinese_punctuation)
                Toggle("日期与时间快捷展开（输入 rq/riqi/date、sj/shijian/time、xq/week 在候选栏直出，绝不抢占首选）", isOn: $config.date_time_shortcuts)
                Toggle("自动规范异形词（如 部份→部分、想像→想象、为甚么→为什么，键盘与语音均生效）", isOn: $config.normalize_variants)
            }

            Section("表情与颜文字联想（100% 离线 · 绝不抢占首选）") {
                Toggle("候选栏联想 Emoji 表情（如：笑哭 → 😂、赞 → 👍，输入 biaoqing 浏览常用表情）", isOn: $config.emoji_suggestions)
                Toggle("候选栏联想颜文字（如：开心 → ヽ(✿ﾟ▽ﾟ)ノ，输入 yanwenzi 浏览全部）", isOn: $config.kaomoji_suggestions)
                Toggle("在终端与 IDE 中静默自动联想（手动输入 biaoqing / yanwenzi 仍可呼出）", isOn: $config.suppress_emoji_in_ide)
                    .disabled(!config.emoji_suggestions && !config.kaomoji_suggestions)
            }

            Section("候选栏外观") {
                VStack(alignment: .leading, spacing: 10) {
                    Text("配色主题（清淡素雅 · 自动适配深浅色模式）")
                        .font(.subheadline)
                        .foregroundStyle(.secondary)
                    LazyVGrid(
                        columns: [
                            GridItem(.flexible(), spacing: 10),
                            GridItem(.flexible(), spacing: 10),
                            GridItem(.flexible(), spacing: 10)
                        ],
                        spacing: 10
                    ) {
                        ForEach(CandidateThemePalette.allCases, id: \.rawValue) { palette in
                            let selected = config.candidate_theme == palette.rawValue
                            Button {
                                config.candidate_theme = palette.rawValue
                            } label: {
                                HStack(spacing: 8) {
                                    ZStack {
                                        Circle()
                                            .fill(
                                                (palette == .system || palette == .appleNative)
                                                    ? Color(nsColor: .windowBackgroundColor)
                                                    : Color(nsColor: palette.panelTint)
                                            )
                                            .frame(width: 22, height: 22)
                                            .overlay(
                                                Circle()
                                                    .stroke(Color(nsColor: palette.borderColor), lineWidth: 1)
                                            )
                                        Circle()
                                            .fill(Color(nsColor: palette.accentColor))
                                            .frame(width: 9, height: 9)
                                    }
                                    VStack(alignment: .leading, spacing: 1) {
                                        Text(palette.displayName)
                                            .font(.callout.weight(selected ? .semibold : .regular))
                                            .foregroundStyle(.primary)
                                        Text(palette.subtitle)
                                            .font(.caption2)
                                            .foregroundStyle(.secondary)
                                    }
                                    Spacer(minLength: 0)
                                }
                                .padding(.horizontal, 10)
                                .padding(.vertical, 8)
                                .background(
                                    RoundedRectangle(cornerRadius: 8)
                                        .fill(
                                            selected
                                                ? Color(nsColor: palette.accentColor).opacity(0.12)
                                                : Color(nsColor: .controlBackgroundColor).opacity(0.55)
                                        )
                                )
                                .overlay(
                                    RoundedRectangle(cornerRadius: 8)
                                        .stroke(
                                            selected
                                                ? Color(nsColor: palette.accentColor)
                                                : Color(nsColor: .separatorColor).opacity(0.45),
                                            lineWidth: selected ? 1.5 : 0.75
                                        )
                                )
                            }
                            .buttonStyle(.plain)
                        }
                    }

                    // Live miniature preview of the selected candidate bar palette, font size & corner geometry.
                    let activePalette = CandidateThemePalette.resolve(config.candidate_theme)
                    let previewFont = CGFloat(min(48, max(13, config.candidate_font_size)))
                    let previewItems = ["清风", "轻风", "清丰", "青峰", "晴风"]
                    // 预览与宿主共用同一个 cornerStyle，圆角才不可能对不上。
                    let previewCellHeight = CandidateAppearance.cellHeight(fontSize: previewFont)
                    let previewCorners = CandidateAppearance.cornerStyle(
                        panelRadius: config.candidate_panel_radius,
                        paddingV: config.candidate_padding_v,
                        cellHeight: previewCellHeight,
                        continuous: true
                    )
                    let previewCellRadius = previewCorners.cellRadius
                    let previewPanelRadius = previewCorners.panelRadius
                    // 格内边距随字号缩放，与宿主 buildCandidateCell 同源。
                    let previewCellInset = max(7.0, round(previewFont * 0.45))
                    ScrollView(.horizontal, showsIndicators: false) {
                        HStack(spacing: 6) {
                            ForEach(Array(previewItems.enumerated()), id: \.offset) { idx, word in
                                HStack(spacing: 3) {
                                    Text("\(idx + 1).")
                                        .font(.system(size: max(11, round(previewFont * 0.82)), weight: .medium, design: .monospaced))
                                        .foregroundStyle(Color(nsColor: idx == 0 ? activePalette.selectedIndexText : activePalette.secondaryText))
                                    Text(word)
                                        .font(.system(size: previewFont, weight: idx == 0 ? .semibold : .regular))
                                        .foregroundStyle(Color(nsColor: idx == 0 ? activePalette.selectedPrimaryText : activePalette.primaryText))
                                }
                                .padding(.horizontal, previewCellInset)
                                .padding(.vertical, 4)
                                .background(
                                    RoundedRectangle(cornerRadius: previewCellRadius)
                                        .fill(Color(nsColor: idx == 0 ? activePalette.selectedBackground : activePalette.normalBackground))
                                )
                            }
                        }
                        .padding(.horizontal, config.candidate_padding_h)
                        .padding(.vertical, config.candidate_padding_v)
                        .background(
                            RoundedRectangle(cornerRadius: previewPanelRadius)
                                .fill(
                                    (activePalette == .system || activePalette == .appleNative)
                                        ? Color(nsColor: .windowBackgroundColor).opacity(0.92)
                                        : Color(nsColor: activePalette.panelTint)
                                )
                        )
                        .overlay(
                            RoundedRectangle(cornerRadius: previewPanelRadius)
                                .stroke(Color(nsColor: activePalette.borderColor), lineWidth: 0.75)
                        )
                        .shadow(color: .black.opacity(0.06), radius: 4, y: 1)
                        .padding(.vertical, 2)
                    }
                }

                CandidateAppearanceControls(config: $config)

                Picker("候选栏排列方向", selection: $config.candidate_layout) {
                    Text("横排单行（按 ↓ 或翻页键可展开 5×5 面板）").tag("horizontal")
                    Text("竖排列表").tag("vertical")
                }
                Stepper("每页候选词数量：\(config.page_size) 个", value: $config.page_size, in: 3...9)
                Picker("候选词字号预设", selection: $config.candidate_font_size) {
                    Text("紧凑 (14 pt)").tag(14)
                    Text("标准 (15 pt，默认)").tag(15)
                    Text("舒适 (17 pt)").tag(17)
                    Text("大号 (19 pt)").tag(19)
                    Text("特大 (22 pt)").tag(22)
                    Text("超大 (24 pt)").tag(24)
                    Text("巨幕 (28 pt)").tag(28)
                    Text("大屏 (32 pt)").tag(32)
                    Text("特大屏 (36 pt)").tag(36)
                    Text("超巨幕 (40 pt)").tag(40)
                    Text("极大 (48 pt)").tag(48)
                    if ![14, 15, 17, 19, 22, 24, 28, 32, 36, 40, 48].contains(config.candidate_font_size) {
                        Text("自定义 (\(config.candidate_font_size) pt)").tag(config.candidate_font_size)
                    }
                }
                Stepper(
                    "精确候选词字号：\(config.candidate_font_size) pt（13–48 pt）",
                    value: $config.candidate_font_size,
                    in: 13...48
                )
            }
        }
        .formStyle(.grouped)
    }

    private var fuzzyPinyinTab: some View {
        Form {
            Section("常用拼写兼容（默认开启）") {
                Toggle("ue ↔ ve（略 lue/lve、虐 nue/nve）", isOn: $config.fuzzy.ue_ve)
            }

            Section("快捷预设（新安装默认全部关闭）") {
                HStack(spacing: 12) {
                    Button("开启全部常用模糊音") {
                        config.fuzzy.z_zh = true
                        config.fuzzy.c_ch = true
                        config.fuzzy.s_sh = true
                        config.fuzzy.an_ang = true
                        config.fuzzy.en_eng = true
                        config.fuzzy.in_ing = true
                        config.fuzzy.ian_iang = true
                        config.fuzzy.uan_uang = true
                    }
                    Button("全部关闭（严格标准音）") {
                        config.fuzzy.z_zh = false
                        config.fuzzy.c_ch = false
                        config.fuzzy.s_sh = false
                        config.fuzzy.n_l = false
                        config.fuzzy.f_h = false
                        config.fuzzy.r_l = false
                        config.fuzzy.an_ang = false
                        config.fuzzy.en_eng = false
                        config.fuzzy.in_ing = false
                        config.fuzzy.ian_iang = false
                        config.fuzzy.uan_uang = false
                    }
                    Spacer()
                }
            }

            Section("声母与韵母模糊对（零词库膨胀实时代数展开）") {
                Grid(alignment: .leading, horizontalSpacing: 24, verticalSpacing: 10) {
                    GridRow {
                        Toggle("z ↔ zh（平翘舌）", isOn: $config.fuzzy.z_zh)
                        Toggle("c ↔ ch（平翘舌）", isOn: $config.fuzzy.c_ch)
                        Toggle("s ↔ sh（平翘舌）", isOn: $config.fuzzy.s_sh)
                    }
                    GridRow {
                        Toggle("an ↔ ang（前后鼻音）", isOn: $config.fuzzy.an_ang)
                        Toggle("en ↔ eng（前后鼻音）", isOn: $config.fuzzy.en_eng)
                        Toggle("in ↔ ing（前后鼻音）", isOn: $config.fuzzy.in_ing)
                    }
                    GridRow {
                        Toggle("ian ↔ iang", isOn: $config.fuzzy.ian_iang)
                        Toggle("uan ↔ uang", isOn: $config.fuzzy.uan_uang)
                        Toggle("n ↔ l（鼻边音）", isOn: $config.fuzzy.n_l)
                    }
                    GridRow {
                        Toggle("f ↔ h", isOn: $config.fuzzy.f_h)
                        Toggle("r ↔ l", isOn: $config.fuzzy.r_l)
                        Spacer()
                    }
                }
            }
        }
        .formStyle(.grouped)
    }

}

/// Material, panel radius and paddings for the floating candidate bar.
private struct CandidateAppearanceControls: View {
    @Binding var config: ChimeConfigDTO

    private var glassSupported: Bool {
        ProcessInfo.processInfo.isOperatingSystemAtLeast(
            OperatingSystemVersion(majorVersion: 26, minorVersion: 0, patchVersion: 0)
        )
    }

    /// 面板圆角的可绘上限：圆弧不能超过面板高度的一半，与宿主同一公式。详见 docs/candidate-corner-geometry.md
    private var panelRadiusCap: Double {
        let cellHeight = CandidateAppearance.cellHeight(fontSize: CGFloat(config.candidate_font_size))
        return CandidateAppearance.clampedRadius(
            24,
            height: cellHeight + 2 * CGFloat(config.candidate_padding_v)
        )
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            Picker("候选栏材质", selection: $config.candidate_material) {
                Text("毛玻璃").tag("vibrancy")
                Text("液态玻璃").tag("glass").disabled(!glassSupported)
            }
            .pickerStyle(.segmented)

            if !glassSupported {
                Text("液态玻璃需 macOS 26 或更高版本；当前系统下宿主自动回退为毛玻璃。")
                    .font(.caption)
                    .foregroundStyle(.secondary)
            } else {
                // 实测：NSGlassEffectView 仅有 style 两档，浓度与折射由 WindowServer 全局施加，无应用内数值参数。
                Text("液态玻璃的浓度与折射跟随系统外观设置，应用内无数值参数。")
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }

            sliderRow("面板圆角", value: $config.candidate_panel_radius, range: 0...panelRadiusCap)
            sliderRow("上下边距", value: $config.candidate_padding_v, range: 0...16)
            sliderRow("左右边距", value: $config.candidate_padding_h, range: 0...24)

            Text("候选格与徽章圆角按同心规则由面板圆角减去上下边距派生，不单独调节。")
                .font(.caption)
                .foregroundStyle(.secondary)
        }
        // 字号或边距改变会移动上限；把已存值夹回新上限，滑杆才不显示一个画不出的数。
        .onChange(of: config) { _, _ in
            let cap = panelRadiusCap
            if config.candidate_panel_radius > cap {
                config.candidate_panel_radius = cap
            }
        }
        .padding(.top, 4)
    }

    private func sliderRow(
        _ title: String,
        value: Binding<Double>,
        range: ClosedRange<Double>
    ) -> some View {
        HStack(spacing: 8) {
            Text(title)
                .font(.callout)
                .frame(width: 72, alignment: .leading)
            Slider(value: value, in: range, step: 0.5)
            Text(String(format: "%.1f", value.wrappedValue))
                .font(.callout.monospacedDigit())
                .foregroundStyle(.primary)
                .frame(width: 34, alignment: .trailing)
        }
    }
}
