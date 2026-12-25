import Foundation

/// Decoded candidate item returned across the narrow C-ABI boundary.
public struct ChimeCandidate: Decodable, Sendable, Equatable {
    public let text: String
    public let score: Float
    public let kind: String
    public let consumed_bytes: Int
}

/// Verified personal acoustic/spelling confusion mapping (`clade:RFC-121`).
public struct ChimePersonalConfusionDTO: Codable, Sendable, Equatable, Identifiable {
    public var id: String { slip_norm }
    public let slip_norm: String
    public let slip_raw: String
    public let canonical: String
    public let context_tags: String
    public let confirm_count: UInt32
    public let confidence: Float
    public let source: String
    public let last_seen_secs: UInt64
    public let enabled: Bool
}

/// Transparent daily evolution report returned by the `RFC-121` Nightly Personalization Flywheel.
public struct ChimeDailyEvolutionReportDTO: Codable, Sendable, Equatable, Identifiable {
    public var id: UInt64 { created_secs }
    public let day_key: String
    public let created_secs: UInt64
    public let mined_edits: Int
    public let new_entities: Int
    public let confusion_added: Int
    public let confusion_confirmed: Int
    public let llm_reviewed: Bool
    public let llm_discovered_phrases: [String]
    public let reranker_trained: Bool
    public let reranker_pairs: Int
    public let lora_trained: Bool
    public let lora_steps: Int
    public let lora_loss_before: Float
    public let lora_loss_after: Float
    public let canary_passed: Bool
    public let canary_score: String
    public let personal_gain: Float
    public let promoted: Bool
    public let rejection_reason: String?
    public let highlights: [String]
}

/// Snapshot combining recent daily evolution reports and personal confusion entries for Settings.
public struct ChimeEvolutionStatusDTO: Codable, Sendable, Equatable {
    public let reports: [ChimeDailyEvolutionReportDTO]
    public let confusions: [ChimePersonalConfusionDTO]
}

/// Synchronous keystroke response snapshot (< 2ms hot path).
public struct ChimeResponse: Decodable, Sendable, Equatable {
    public let handled: Bool
    public let committed_text: String
    public let preedit_text: String
    public let candidates: [ChimeCandidate]
    public let highlighted_index: Int
    public let page_index: Int
    public let total_pages: Int
    public let inline_english_mode: Bool
    public let chinese_punctuation: Bool
    public let grid_expanded: Bool
    public let ghost_text: String
    public let candidate_layout: String
    public let candidate_font_size: Int
    public let show_status_toast: Bool
    public let replace_prev_chars: Int
    public let toast_override: String
    public let generation_id: UInt64

    enum CodingKeys: String, CodingKey {
        case handled
        case committed_text
        case preedit_text
        case candidates
        case highlighted_index
        case page_index
        case total_pages
        case inline_english_mode
        case chinese_punctuation
        case grid_expanded
        case ghost_text
        case candidate_layout
        case candidate_font_size
        case show_status_toast
        case replace_prev_chars
        case toast_override
        case generation_id
    }

    public init(
        handled: Bool,
        committed_text: String,
        preedit_text: String,
        candidates: [ChimeCandidate],
        highlighted_index: Int,
        page_index: Int,
        total_pages: Int,
        inline_english_mode: Bool,
        chinese_punctuation: Bool,
        grid_expanded: Bool,
        ghost_text: String,
        candidate_layout: String,
        candidate_font_size: Int = 15,
        show_status_toast: Bool = true,
        replace_prev_chars: Int = 0,
        toast_override: String = "",
        generation_id: UInt64
    ) {
        self.handled = handled
        self.committed_text = committed_text
        self.preedit_text = preedit_text
        self.candidates = candidates
        self.highlighted_index = highlighted_index
        self.page_index = page_index
        self.total_pages = total_pages
        self.inline_english_mode = inline_english_mode
        self.chinese_punctuation = chinese_punctuation
        self.grid_expanded = grid_expanded
        self.ghost_text = ghost_text
        self.candidate_layout = candidate_layout
        self.candidate_font_size = candidate_font_size
        self.show_status_toast = show_status_toast
        self.replace_prev_chars = replace_prev_chars
        self.toast_override = toast_override
        self.generation_id = generation_id
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        self.handled = try c.decode(Bool.self, forKey: .handled)
        self.committed_text = try c.decode(String.self, forKey: .committed_text)
        self.preedit_text = try c.decode(String.self, forKey: .preedit_text)
        self.candidates = try c.decode([ChimeCandidate].self, forKey: .candidates)
        self.highlighted_index = try c.decode(Int.self, forKey: .highlighted_index)
        self.page_index = try c.decode(Int.self, forKey: .page_index)
        self.total_pages = try c.decode(Int.self, forKey: .total_pages)
        self.inline_english_mode = try c.decode(Bool.self, forKey: .inline_english_mode)
        self.chinese_punctuation = try c.decode(Bool.self, forKey: .chinese_punctuation)
        self.grid_expanded = try c.decode(Bool.self, forKey: .grid_expanded)
        self.ghost_text = try c.decode(String.self, forKey: .ghost_text)
        self.candidate_layout = try c.decode(String.self, forKey: .candidate_layout)
        self.candidate_font_size = (try? c.decode(Int.self, forKey: .candidate_font_size)) ?? 15
        self.show_status_toast = (try? c.decode(Bool.self, forKey: .show_status_toast)) ?? true
        self.replace_prev_chars = (try? c.decode(Int.self, forKey: .replace_prev_chars)) ?? 0
        self.toast_override = (try? c.decode(String.self, forKey: .toast_override)) ?? ""
        self.generation_id = try c.decode(UInt64.self, forKey: .generation_id)
    }

    public static let unhandled = ChimeResponse(
        handled: false,
        committed_text: "",
        preedit_text: "",
        candidates: [],
        highlighted_index: 0,
        page_index: 0,
        total_pages: 0,
        inline_english_mode: false,
        chinese_punctuation: true,
        grid_expanded: false,
        ghost_text: "",
        candidate_layout: "horizontal",
        candidate_font_size: 15,
        show_status_toast: true,
        generation_id: 0
    )
}

/// Fuzzy Pinyin configuration mirrored for SwiftUI Settings binding.
public struct ChimeFuzzyDTO: Codable, Sendable, Equatable {
    public var z_zh: Bool
    public var c_ch: Bool
    public var s_sh: Bool
    public var n_l: Bool
    public var f_h: Bool
    public var r_l: Bool
    public var an_ang: Bool
    public var en_eng: Bool
    public var in_ing: Bool
    public var ian_iang: Bool
    public var uan_uang: Bool
    public var ue_ve: Bool
    public var fuzzy_penalty: Float

    public static let `default` = ChimeFuzzyDTO(
        z_zh: false, c_ch: false, s_sh: false, n_l: false, f_h: false, r_l: false,
        an_ang: false, en_eng: false, in_ing: false, ian_iang: false, uan_uang: false,
        ue_ve: true,
        fuzzy_penalty: 0.52
    )

    public init(
        z_zh: Bool, c_ch: Bool, s_sh: Bool, n_l: Bool, f_h: Bool, r_l: Bool,
        an_ang: Bool, en_eng: Bool, in_ing: Bool, ian_iang: Bool, uan_uang: Bool,
        ue_ve: Bool = true,
        fuzzy_penalty: Float = 0.52
    ) {
        self.z_zh = z_zh
        self.c_ch = c_ch
        self.s_sh = s_sh
        self.n_l = n_l
        self.f_h = f_h
        self.r_l = r_l
        self.an_ang = an_ang
        self.en_eng = en_eng
        self.in_ing = in_ing
        self.ian_iang = ian_iang
        self.uan_uang = uan_uang
        self.ue_ve = ue_ve
        self.fuzzy_penalty = fuzzy_penalty
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        self.z_zh = try c.decodeIfPresent(Bool.self, forKey: .z_zh) ?? false
        self.c_ch = try c.decodeIfPresent(Bool.self, forKey: .c_ch) ?? false
        self.s_sh = try c.decodeIfPresent(Bool.self, forKey: .s_sh) ?? false
        self.n_l = try c.decodeIfPresent(Bool.self, forKey: .n_l) ?? false
        self.f_h = try c.decodeIfPresent(Bool.self, forKey: .f_h) ?? false
        self.r_l = try c.decodeIfPresent(Bool.self, forKey: .r_l) ?? false
        self.an_ang = try c.decodeIfPresent(Bool.self, forKey: .an_ang) ?? false
        self.en_eng = try c.decodeIfPresent(Bool.self, forKey: .en_eng) ?? false
        self.in_ing = try c.decodeIfPresent(Bool.self, forKey: .in_ing) ?? false
        self.ian_iang = try c.decodeIfPresent(Bool.self, forKey: .ian_iang) ?? false
        self.uan_uang = try c.decodeIfPresent(Bool.self, forKey: .uan_uang) ?? false
        self.ue_ve = try c.decodeIfPresent(Bool.self, forKey: .ue_ve) ?? true
        self.fuzzy_penalty = try c.decodeIfPresent(Float.self, forKey: .fuzzy_penalty) ?? 0.52
    }
}

/// Offline MLX hold-to-talk voice dictation settings (`[voice]` in `config.toml`).
public struct ChimeVoiceConfigDTO: Codable, Sendable, Equatable {
    public var enabled: Bool
    public var hotkey: String
    public var trigger_mode: String
    public var live_preview: Bool
    public var context_biasing: Bool
    public var max_record_secs: UInt64
    public var output_style: String
    public var custom_fillers: String
    public var debug_mode: Bool
    public var allow_clipboard_fallback: Bool
    public var auto_unload_idle: Bool
    public var idle_unload_minutes: UInt64

    /// Effective worker idle exit timeout in seconds (`0` = stay resident forever).
    public var effectiveIdleTimeoutSecs: UInt64 {
        guard auto_unload_idle else { return 0 }
        return min(1440, max(1, idle_unload_minutes)) * 60
    }

    public static let `default` = ChimeVoiceConfigDTO(
        enabled: false,
        hotkey: "right_option",
        trigger_mode: "hold",
        live_preview: true,
        context_biasing: true,
        max_record_secs: 600,
        output_style: "light_clean",
        custom_fillers: "",
        debug_mode: false,
        allow_clipboard_fallback: false,
        auto_unload_idle: false,
        idle_unload_minutes: 5
    )

    public init(
        enabled: Bool = false,
        hotkey: String = "right_option",
        trigger_mode: String = "hold",
        live_preview: Bool = true,
        context_biasing: Bool = true,
        max_record_secs: UInt64 = 600,
        output_style: String = "light_clean",
        custom_fillers: String = "",
        debug_mode: Bool = false,
        allow_clipboard_fallback: Bool = false,
        auto_unload_idle: Bool = false,
        idle_unload_minutes: UInt64 = 5
    ) {
        self.enabled = enabled
        self.hotkey = hotkey
        self.trigger_mode = trigger_mode
        self.live_preview = live_preview
        self.context_biasing = context_biasing
        self.max_record_secs = max_record_secs
        self.output_style = output_style
        self.custom_fillers = custom_fillers
        self.debug_mode = debug_mode
        self.allow_clipboard_fallback = allow_clipboard_fallback
        self.auto_unload_idle = auto_unload_idle
        self.idle_unload_minutes = idle_unload_minutes
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        let d = Self.default
        self.enabled = try c.decodeIfPresent(Bool.self, forKey: .enabled) ?? d.enabled
        self.hotkey = try c.decodeIfPresent(String.self, forKey: .hotkey) ?? d.hotkey
        self.trigger_mode = try c.decodeIfPresent(String.self, forKey: .trigger_mode) ?? d.trigger_mode
        self.live_preview = try c.decodeIfPresent(Bool.self, forKey: .live_preview) ?? d.live_preview
        self.context_biasing = try c.decodeIfPresent(Bool.self, forKey: .context_biasing) ?? d.context_biasing
        self.max_record_secs = try c.decodeIfPresent(UInt64.self, forKey: .max_record_secs) ?? d.max_record_secs
        self.output_style = try c.decodeIfPresent(String.self, forKey: .output_style) ?? d.output_style
        self.custom_fillers = try c.decodeIfPresent(String.self, forKey: .custom_fillers) ?? d.custom_fillers
        self.debug_mode = try c.decodeIfPresent(Bool.self, forKey: .debug_mode) ?? d.debug_mode
        self.allow_clipboard_fallback = try c.decodeIfPresent(Bool.self, forKey: .allow_clipboard_fallback) ?? d.allow_clipboard_fallback
        self.auto_unload_idle = try c.decodeIfPresent(Bool.self, forKey: .auto_unload_idle) ?? d.auto_unload_idle
        self.idle_unload_minutes = try c.decodeIfPresent(UInt64.self, forKey: .idle_unload_minutes) ?? d.idle_unload_minutes
    }
}

/// Full engine configuration mirrored for SwiftUI Settings binding.
public struct ChimeConfigDTO: Codable, Sendable, Equatable {
    public var scheme: String
    public var fuzzy: ChimeFuzzyDTO
    public var pangu_spacing: Bool
    public var chinese_punctuation: Bool
    public var english_toggle_key: String
    public var shift_commit_mode: String
    public var reset_to_chinese_on_activate: Bool
    public var uppercase_triggers_english: Bool
    public var english_auto_correct: Bool
    public var show_status_toast: Bool
    public var show_menu_bar_en_badge: Bool
    public var menu_bar_en_icon: String
    public var menu_bar_en_custom_text: String
    public var minus_equal_paging: Bool
    public var bracket_paging: Bool
    public var comma_period_paging: Bool
    public var semicolon_apostrophe_select: Bool
    public var record_training_samples: Bool
    public var anti_jitter_ms: UInt64
    public var page_size: Int
    public var candidate_font_size: Int
    public var candidate_layout: String
    public var candidate_theme: String
    public var candidate_material: String
    public var candidate_panel_radius: Double
    public var candidate_padding_v: Double
    public var candidate_padding_h: Double
    public var auto_check_updates: Bool
    public var network_proxy: String
    public var date_time_shortcuts: Bool
    public var single_letter_shortcuts: Bool
    public var emoji_suggestions: Bool
    public var kaomoji_suggestions: Bool
    public var suppress_emoji_in_ide: Bool
    public var tier2_enabled: Bool
    public var tier2_model_dir: String
    public var tier2_margin_threshold: Double
    public var tier2_alpha: Double
    public var neural_ghost_tab: Bool
    public var smart_punct_ghost: Bool
    public var normalize_variants: Bool
    public var voice: ChimeVoiceConfigDTO

    public static let `default` = ChimeConfigDTO(
        scheme: "full",
        fuzzy: .default,
        pangu_spacing: true,
        chinese_punctuation: true,
        english_toggle_key: "both_shift",
        shift_commit_mode: "commit_and_toggle",
        reset_to_chinese_on_activate: false,
        uppercase_triggers_english: true,
        english_auto_correct: true,
        show_status_toast: true,
        show_menu_bar_en_badge: true,
        menu_bar_en_icon: "boxed_ying",
        menu_bar_en_custom_text: "英",
        minus_equal_paging: true,
        bracket_paging: false,
        comma_period_paging: false,
        semicolon_apostrophe_select: false,
        record_training_samples: false,
        anti_jitter_ms: 60,
        page_size: 5,
        candidate_font_size: 15,
        candidate_layout: "horizontal",
        candidate_theme: "system",
        candidate_material: "vibrancy",
        candidate_panel_radius: 11.0,
        candidate_padding_v: 7.0,
        candidate_padding_h: 10.0,
        auto_check_updates: true,
        network_proxy: "",
        date_time_shortcuts: true,
        single_letter_shortcuts: false,
        emoji_suggestions: true,
        kaomoji_suggestions: true,
        suppress_emoji_in_ide: false,
        tier2_enabled: false,
        tier2_model_dir: "",
        tier2_margin_threshold: 2.2,
        tier2_alpha: 0.45,
        neural_ghost_tab: true,
        smart_punct_ghost: true,
        normalize_variants: true,
        voice: .default
    )

    public init(
        scheme: String,
        fuzzy: ChimeFuzzyDTO,
        pangu_spacing: Bool,
        chinese_punctuation: Bool,
        english_toggle_key: String,
        shift_commit_mode: String,
        reset_to_chinese_on_activate: Bool = false,
        uppercase_triggers_english: Bool,
        english_auto_correct: Bool,
        show_status_toast: Bool,
        show_menu_bar_en_badge: Bool = true,
        menu_bar_en_icon: String = "boxed_ying",
        menu_bar_en_custom_text: String = "英",
        minus_equal_paging: Bool,
        bracket_paging: Bool,
        comma_period_paging: Bool,
        semicolon_apostrophe_select: Bool,
        record_training_samples: Bool,
        anti_jitter_ms: UInt64,
        page_size: Int,
        candidate_font_size: Int,
        candidate_layout: String,
        candidate_theme: String = "system",
        candidate_material: String = "vibrancy",
        candidate_panel_radius: Double = 11.0,
        candidate_padding_v: Double = 7.0,
        candidate_padding_h: Double = 10.0,
        auto_check_updates: Bool,
        network_proxy: String = "",
        date_time_shortcuts: Bool = true,
        single_letter_shortcuts: Bool = false,
        emoji_suggestions: Bool,
        kaomoji_suggestions: Bool,
        suppress_emoji_in_ide: Bool,
        tier2_enabled: Bool = false,
        tier2_model_dir: String = "",
        tier2_margin_threshold: Double = 2.2,
        tier2_alpha: Double = 0.45,
        neural_ghost_tab: Bool = true,
        smart_punct_ghost: Bool = true,
        normalize_variants: Bool = true,
        voice: ChimeVoiceConfigDTO = .default
    ) {
        self.scheme = scheme
        self.fuzzy = fuzzy
        self.pangu_spacing = pangu_spacing
        self.chinese_punctuation = chinese_punctuation
        self.english_toggle_key = english_toggle_key
        self.shift_commit_mode = shift_commit_mode
        self.reset_to_chinese_on_activate = reset_to_chinese_on_activate
        self.uppercase_triggers_english = uppercase_triggers_english
        self.english_auto_correct = english_auto_correct
        self.show_status_toast = show_status_toast
        self.show_menu_bar_en_badge = show_menu_bar_en_badge
        self.menu_bar_en_icon = menu_bar_en_icon
        self.menu_bar_en_custom_text = menu_bar_en_custom_text
        self.minus_equal_paging = minus_equal_paging
        self.bracket_paging = bracket_paging
        self.comma_period_paging = comma_period_paging
        self.semicolon_apostrophe_select = semicolon_apostrophe_select
        self.record_training_samples = record_training_samples
        self.anti_jitter_ms = anti_jitter_ms
        self.page_size = page_size
        self.candidate_font_size = candidate_font_size
        self.candidate_layout = candidate_layout
        self.candidate_theme = candidate_theme
        self.candidate_material = candidate_material
        self.candidate_panel_radius = candidate_panel_radius
        self.candidate_padding_v = candidate_padding_v
        self.candidate_padding_h = candidate_padding_h
        self.auto_check_updates = auto_check_updates
        self.network_proxy = network_proxy
        self.date_time_shortcuts = date_time_shortcuts
        self.single_letter_shortcuts = single_letter_shortcuts
        self.emoji_suggestions = emoji_suggestions
        self.kaomoji_suggestions = kaomoji_suggestions
        self.suppress_emoji_in_ide = suppress_emoji_in_ide
        self.tier2_enabled = tier2_enabled
        self.tier2_model_dir = tier2_model_dir
        self.tier2_margin_threshold = tier2_margin_threshold
        self.tier2_alpha = tier2_alpha
        self.neural_ghost_tab = neural_ghost_tab
        self.smart_punct_ghost = smart_punct_ghost
        self.normalize_variants = normalize_variants
        self.voice = voice
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        self.scheme = try c.decodeIfPresent(String.self, forKey: .scheme) ?? "full"
        self.fuzzy = try c.decodeIfPresent(ChimeFuzzyDTO.self, forKey: .fuzzy) ?? .default
        self.pangu_spacing = try c.decodeIfPresent(Bool.self, forKey: .pangu_spacing) ?? true
        self.chinese_punctuation = try c.decodeIfPresent(Bool.self, forKey: .chinese_punctuation) ?? true
        self.english_toggle_key = try c.decodeIfPresent(String.self, forKey: .english_toggle_key) ?? "both_shift"
        self.shift_commit_mode = try c.decodeIfPresent(String.self, forKey: .shift_commit_mode) ?? "commit_and_toggle"
        self.reset_to_chinese_on_activate = try c.decodeIfPresent(Bool.self, forKey: .reset_to_chinese_on_activate) ?? false
        self.uppercase_triggers_english = try c.decodeIfPresent(Bool.self, forKey: .uppercase_triggers_english) ?? true
        self.english_auto_correct = try c.decodeIfPresent(Bool.self, forKey: .english_auto_correct) ?? true
        self.show_status_toast = try c.decodeIfPresent(Bool.self, forKey: .show_status_toast) ?? true
        self.show_menu_bar_en_badge = try c.decodeIfPresent(Bool.self, forKey: .show_menu_bar_en_badge) ?? true
        self.menu_bar_en_icon = try c.decodeIfPresent(String.self, forKey: .menu_bar_en_icon) ?? "boxed_ying"
        self.menu_bar_en_custom_text = try c.decodeIfPresent(String.self, forKey: .menu_bar_en_custom_text) ?? "英"
        self.minus_equal_paging = try c.decodeIfPresent(Bool.self, forKey: .minus_equal_paging) ?? true
        self.bracket_paging = try c.decodeIfPresent(Bool.self, forKey: .bracket_paging) ?? false
        self.comma_period_paging = try c.decodeIfPresent(Bool.self, forKey: .comma_period_paging) ?? false
        self.semicolon_apostrophe_select = try c.decodeIfPresent(Bool.self, forKey: .semicolon_apostrophe_select) ?? false
        self.record_training_samples = try c.decodeIfPresent(Bool.self, forKey: .record_training_samples) ?? false
        self.anti_jitter_ms = try c.decodeIfPresent(UInt64.self, forKey: .anti_jitter_ms) ?? 60
        self.page_size = try c.decodeIfPresent(Int.self, forKey: .page_size) ?? 5
        self.candidate_font_size = try c.decodeIfPresent(Int.self, forKey: .candidate_font_size) ?? 15
        self.candidate_layout = try c.decodeIfPresent(String.self, forKey: .candidate_layout) ?? "horizontal"
        self.candidate_theme = try c.decodeIfPresent(String.self, forKey: .candidate_theme) ?? "system"
        self.candidate_material = try c.decodeIfPresent(String.self, forKey: .candidate_material) ?? "vibrancy"
        self.candidate_panel_radius = try c.decodeIfPresent(Double.self, forKey: .candidate_panel_radius) ?? 11.0
        self.candidate_padding_v = try c.decodeIfPresent(Double.self, forKey: .candidate_padding_v) ?? 7.0
        self.candidate_padding_h = try c.decodeIfPresent(Double.self, forKey: .candidate_padding_h) ?? 10.0
        self.auto_check_updates = try c.decodeIfPresent(Bool.self, forKey: .auto_check_updates) ?? true
        self.network_proxy = try c.decodeIfPresent(String.self, forKey: .network_proxy) ?? ""
        self.date_time_shortcuts = try c.decodeIfPresent(Bool.self, forKey: .date_time_shortcuts) ?? true
        self.single_letter_shortcuts = try c.decodeIfPresent(Bool.self, forKey: .single_letter_shortcuts) ?? false
        self.emoji_suggestions = try c.decodeIfPresent(Bool.self, forKey: .emoji_suggestions) ?? true
        self.kaomoji_suggestions = try c.decodeIfPresent(Bool.self, forKey: .kaomoji_suggestions) ?? true
        self.suppress_emoji_in_ide = try c.decodeIfPresent(Bool.self, forKey: .suppress_emoji_in_ide) ?? false
        self.tier2_enabled = try c.decodeIfPresent(Bool.self, forKey: .tier2_enabled) ?? false
        self.tier2_model_dir = try c.decodeIfPresent(String.self, forKey: .tier2_model_dir) ?? ""
        self.tier2_margin_threshold = try c.decodeIfPresent(Double.self, forKey: .tier2_margin_threshold) ?? 2.2
        self.tier2_alpha = try c.decodeIfPresent(Double.self, forKey: .tier2_alpha) ?? 0.45
        self.neural_ghost_tab = try c.decodeIfPresent(Bool.self, forKey: .neural_ghost_tab) ?? true
        self.smart_punct_ghost = try c.decodeIfPresent(Bool.self, forKey: .smart_punct_ghost) ?? true
        self.normalize_variants = try c.decodeIfPresent(Bool.self, forKey: .normalize_variants) ?? true
        self.voice = try c.decodeIfPresent(ChimeVoiceConfigDTO.self, forKey: .voice) ?? .default
    }
}

/// Summary of a mounted `.imepack` cartridge reported by `chime_get_status_json`.
public struct ChimeInstalledPackDTO: Decodable, Sendable, Equatable, Identifiable {
    public let id: String
    public let name: String
    public let version: String
    public let has_lora: Bool
}

/// Live engine diagnostic metrics displayed in SwiftUI Settings.
public struct ChimeStatusDTO: Decodable, Sendable, Equatable {
    public let scheme: String
    public let pinyin_keys: Int
    public let word_entries: Int
    public let learned_habits: Int
    public let neural_loaded: Bool
    public let tier2_loaded: Bool?
    public let tier2_model_dir: String?
    public let installed_packs: Int?
    public let active_loras: Int?
    public let pack_details: [ChimeInstalledPackDTO]?
}
