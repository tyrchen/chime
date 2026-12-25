//! Chime IME core session state machine, bounded LRU session pool, smart Chinese punctuation,
//! step-by-step partial selection, candidate paging, `Tab` typo rollback, and Stage-2 async
//! reranking.

#![forbid(unsafe_code)]

pub mod config;
mod context_bus;
pub mod datetime;
pub mod domain;
pub mod emoji;
pub mod evolution;
mod inline_english;
pub mod key;
pub mod metrics;
pub mod personalize;
pub mod punctuation;
#[cfg(feature = "neural-mlx")]
mod route_a;
pub mod sanitize;
mod session;
pub mod tuning;
mod voice_bridge;

#[cfg(feature = "neural-mlx")]
use std::collections::HashMap;
use std::{
    collections::VecDeque,
    path::{Path, PathBuf},
    sync::Arc,
    time::{Duration, Instant},
};

#[cfg(feature = "neural-mlx")]
use chime_decoder::apply_anti_jitter_freeze_window;
pub use chime_decoder::{Candidate, NeuralReranker};
use chime_decoder::{DecodeContext, LatticeDecoder, MatchKind};
use chime_lexicon::{
    CompiledDictBuilder, Lexicon, TypingSample, UserStore, VariantNormalizer,
    decode_dict_text_bytes, import_macos_text_replacements, parse_bdict_bytes,
    parse_rime_dict_yaml, parse_scel_bytes, parse_tsv_dict,
};
pub use chime_lexicon::{StaticLexiconLookup, UserSyncImportReport, UserSyncSnapshot};
#[cfg(feature = "neural-mlx")]
use chime_neural::{AsyncRerankHandle, LoraMountSpec, Tier2Config};
#[cfg(feature = "neural-mlx")]
pub use chime_neural::{
    AsyncWakeCallback, VoiceLmRescueClient, VoiceLmRescueRequest, VoiceLmRescueResult,
};
use chime_phonetics::{ShuangpinScheme, char_tone_mask_for_syllable, format_segmented_preedit};
pub use chime_phonetics::{TouchKeyAlt, TouchKeyHint};
use serde::{Deserialize, Serialize};
use thiserror::Error;

pub use crate::{
    config::{
        CandidateLayout, CandidateMaterial, CandidateTheme, ChimeConfig, ConfigError,
        EnglishToggleKey, ShiftCommitMode, VoiceConfig,
    },
    domain::{EntityScope, GenerationId, KeyStrokeBuffer, RollingContext, SessionId},
    key::{KeyEvent, VirtualKey},
    metrics::{RuntimeCounters, RuntimeCountersSnapshot},
    personalize::{
        ImePackManifest, InstalledImePack, PackBuildOptions, PersonalizeError, TrainingRecord,
        build_colab_training_jsonl, build_imepack_dir, build_imepack_v2, discover_installed_packs,
        install_imepack_dir,
    },
    punctuation::PunctuationState,
    sanitize::{SanitizeReport, sanitize_corpus_text},
    tuning::{
        EntityTuningConfig, FusionWeightsConfig, MergeTuningConfig, TimingBudgetConfig,
        TuningConfig,
    },
};
use crate::{
    context_bus::EntityContextBus,
    session::{InputSession, LastAutoCommit},
    voice_bridge::find_phonetic_repair_span,
};

/// Maximum concurrent sessions retained in Rust regardless of leaked `IMKInputController` shells.
pub const MAX_ACTIVE_SESSIONS: usize = 32;

/// Errors raised when importing external dictionaries/packs or reloading `ChimeEngine`.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum EngineError {
    /// Configuration error.
    #[error(transparent)]
    Config(#[from] ConfigError),
    /// Lexicon / `SQLite` / `mmap` error.
    #[error(transparent)]
    Lexicon(#[from] chime_lexicon::LexiconError),
    /// Neural model load error.
    #[cfg(feature = "neural-mlx")]
    #[error(transparent)]
    Neural(#[from] chime_neural::NeuralError),
    /// Personalization pack error.
    #[error(transparent)]
    Personalize(#[from] PersonalizeError),
    /// I/O error.
    #[error("engine I/O error: {0}")]
    Io(#[from] std::io::Error),
}

/// Snapshot returned synchronously (<2ms) to the Swift UI on every keystroke or navigation action.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[allow(clippy::struct_excessive_bools)]
pub struct EngineResponse {
    /// True if the IME consumed the keystroke; false if `macOS` should pass it to the client app.
    pub handled: bool,
    /// Text to commit immediately to `NSTextInputClient.insertText`.
    pub committed_text: String,
    /// Formatted inline marked preedit text (`今天 wo'men` or `ni'hao`).
    pub preedit_text: String,
    /// Current page of ranked candidates for the non-activating `NSPanel`.
    pub candidates: Vec<Candidate>,
    /// Highlighted candidate index (`0..candidates.len()`) within the current page.
    pub highlighted_index: usize,
    /// Current 0-based page index.
    pub page_index: usize,
    /// Total number of candidate pages available.
    pub total_pages: usize,
    /// Total number of ranked candidates available across all pages (`0` when not composing).
    #[serde(default)]
    pub total_candidates: usize,
    /// Per-candidate 4-bit Mandarin tone mask for the candidate's leading CJK character
    /// (`bit 0` = tone 1 .. `bit 3` = tone 4; `0` for non-CJK/neutral), aligned 1:1 with
    /// `candidates`.
    #[serde(default)]
    pub candidate_tones: Vec<u8>,
    /// True when inline English pass-through mode is toggled on.
    pub inline_english_mode: bool,
    /// True when Chinese full-width smart punctuation (`。，`) is active (`false` = ASCII `.,`).
    pub chinese_punctuation: bool,
    /// True when the candidate panel is expanded into the `5x5` 2D grid (`↓` key).
    pub grid_expanded: bool,
    /// Next-clause contextual auto-completion preview (`⇥ ，千金散尽还复来`) ready for `Tab`.
    pub ghost_text: String,
    /// Candidate window layout orientation (`horizontal` or `vertical`).
    pub candidate_layout: CandidateLayout,
    /// Candidate font size in points (`13..=20`).
    pub candidate_font_size: u32,
    /// Whether to display a brief HUD badge near the cursor on mode/punctuation switch.
    pub show_status_toast: bool,
    /// Number of characters immediately preceding the cursor to replace when committing an inline
    /// `En`-mode spelling correction or `Backspace` undo (`0` for normal insertion).
    #[serde(default)]
    pub replace_prev_chars: usize,
    /// Optional custom status toast text (e.g. `"teh → the"` or `"已撤回 → teh"`).
    #[serde(default)]
    pub toast_override: String,
    /// Monotonic keystroke generation ID for anti-jitter async rerank validation.
    pub generation_id: u64,
}

/// Lazy slice of ranked candidates returned for continuous mobile scrolling without serializing
/// hundreds of rare characters on every keystroke.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct CandidateSliceResponse {
    /// Starting 0-based global candidate index of `candidates`.
    pub offset: usize,
    /// Total number of ranked candidates currently available in the active session.
    pub total_candidates: usize,
    /// Ranked candidate slice covering `offset..offset + candidates.len()`.
    pub candidates: Vec<Candidate>,
    /// Per-candidate 4-bit Mandarin tone mask (`bit 0` = tone 1 .. `bit 3` = tone 4; `0` for
    /// non-CJK/neutral), aligned 1:1 with `candidates`.
    #[serde(default)]
    pub candidate_tones: Vec<u8>,
}

/// Summary of a single mounted `.imepack` cartridge reported to the `macOS` Preferences window.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct InstalledPackSummary {
    /// Canonical cartridge slug (`"classics-poetry"`, `"tech-developer"`, …).
    pub id: String,
    /// Human-readable display name.
    pub name: String,
    /// Installed cartridge version string.
    pub version: String,
    /// True if this cartridge mounts a `LoRA` adapter onto Metal GPU.
    pub has_lora: bool,
}

/// Runtime status summary displayed in the `macOS` Preferences window.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct EngineStatus {
    /// Active keyboard scheme name.
    pub scheme: ShuangpinScheme,
    /// Total indexed Pinyin reading groups across static + user layers.
    pub pinyin_keys: usize,
    /// Total word entries across static + user layers.
    pub word_entries: usize,
    /// Learned user habits in `SQLite` WAL store.
    pub learned_habits: usize,
    /// True if a Stage-2 `Safetensors` neural reranker is active.
    pub neural_loaded: bool,
    /// True if an optional local Tier-2 MLX reranker (`Qwen3-1.7B/4B-Base` 4-bit) is mounted.
    #[serde(default)]
    pub tier2_loaded: bool,
    /// Resolved path of the mounted or detected local Tier-2 model directory, if any.
    #[serde(default)]
    pub tier2_model_dir: String,
    /// Number of installed `.imepack` cartridges mounted from `packs/`.
    #[serde(default)]
    pub installed_packs: usize,
    /// Number of active `Multi-LoRA` sidecar adapters mounted on Metal GPU.
    #[serde(default)]
    pub active_loras: usize,
    /// Detailed metadata for each mounted `.imepack` cartridge.
    #[serde(default)]
    pub pack_details: Vec<InstalledPackSummary>,
}

#[cfg(feature = "neural-mlx")]
#[derive(Default)]
struct AsyncWakeSlot(Option<AsyncWakeCallback>);

#[cfg(feature = "neural-mlx")]
impl std::fmt::Debug for AsyncWakeSlot {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_tuple("AsyncWakeSlot")
            .field(&self.0.is_some())
            .finish()
    }
}

/// Core IME engine managing layered `mmap` lexicons, `SQLite` WAL user store, Stage-2 worker, and
/// LRU sessions.
#[derive(Debug)]
pub struct ChimeEngine {
    app_support_dir: Option<PathBuf>,
    bundle_resources_dir: Option<PathBuf>,
    config: ChimeConfig,
    lexicon: Lexicon,
    user_store: UserStore,
    variant_normalizer: VariantNormalizer,
    decoder: LatticeDecoder,
    #[cfg(feature = "neural-mlx")]
    async_reranker: Option<AsyncRerankHandle>,
    #[cfg(feature = "neural-mlx")]
    async_wake_cb: AsyncWakeSlot,
    installed_packs_count: usize,
    installed_packs_meta: Vec<InstalledPackSummary>,
    inline_english_mode: bool,
    sessions: VecDeque<InputSession>,
    next_session_id: u64,
    /// Unified RAM-only cross-window/cross-modal entity & per-app sliding context bus.
    entity_bus: EntityContextBus,
    /// Strongly-typed tuning hyperparameters (loadable from TOML via `CHIME_TUNING_CONFIG` or
    /// [`ChimeEngine::set_tuning_config`], `clade:RFC-64` M5.2).
    tuning: TuningConfig,
    /// Lock-free runtime diagnostic counters (`clade:RFC-64` M0.7).
    counters: RuntimeCounters,
}

impl Default for ChimeEngine {
    fn default() -> Self {
        Self::new(ChimeConfig::default())
    }
}

impl ChimeEngine {
    /// Initializes an in-memory engine with built-in seed vocabulary (ideal for unit tests &
    /// stateless CLI).
    #[must_use]
    pub fn new(config: ChimeConfig) -> Self {
        Self {
            app_support_dir: None,
            bundle_resources_dir: None,
            config,
            lexicon: Lexicon::with_builtin_seed(),
            user_store: UserStore::new(),
            variant_normalizer: VariantNormalizer::with_builtin_rules(),
            decoder: LatticeDecoder::new(),
            #[cfg(feature = "neural-mlx")]
            async_reranker: None,
            #[cfg(feature = "neural-mlx")]
            async_wake_cb: AsyncWakeSlot::default(),
            installed_packs_count: 0,
            installed_packs_meta: Vec::new(),
            inline_english_mode: false,
            sessions: VecDeque::with_capacity(MAX_ACTIVE_SESSIONS),
            next_session_id: 1,
            entity_bus: EntityContextBus::new(),
            tuning: TuningConfig::load_from_env(),
            counters: RuntimeCounters::default(),
        }
    }

    /// Initializes an engine with pre-mounted [`Lexicon`], [`UserStore`], and optional MLX GPU
    /// worker (used by engine-level timing benchmarks and integration tests).
    #[cfg(feature = "neural-mlx")]
    #[must_use]
    pub fn with_custom_assets(
        config: ChimeConfig,
        lexicon: Lexicon,
        user_store: UserStore,
        async_reranker: Option<AsyncRerankHandle>,
        tuning: TuningConfig,
    ) -> Self {
        if let Some(worker) = async_reranker.as_ref() {
            worker.set_search_config(tuning.beam, tuning.channel);
        }
        Self {
            app_support_dir: None,
            bundle_resources_dir: None,
            config,
            lexicon,
            user_store,
            variant_normalizer: VariantNormalizer::with_builtin_rules(),
            decoder: LatticeDecoder::new(),
            async_reranker,
            async_wake_cb: AsyncWakeSlot::default(),
            installed_packs_count: 0,
            installed_packs_meta: Vec::new(),
            inline_english_mode: false,
            sessions: VecDeque::with_capacity(MAX_ACTIVE_SESSIONS),
            next_session_id: 1,
            entity_bus: EntityContextBus::new(),
            tuning,
            counters: RuntimeCounters::default(),
        }
    }

    /// Returns the active [`TuningConfig`].
    #[must_use]
    pub const fn tuning_config(&self) -> TuningConfig {
        self.tuning
    }

    /// Registers a push-notification callback fired by the background Metal GPU worker immediately
    /// after emitting an async Route-A, rerank, or ghost result (`clade:RFC-64` M4.2).
    #[cfg(feature = "neural-mlx")]
    pub fn set_async_wake_callback(&mut self, cb: Option<AsyncWakeCallback>) {
        self.async_wake_cb.0.clone_from(&cb);
        if let Some(worker) = self.async_reranker.as_ref() {
            worker.set_wake_callback(cb);
        }
    }

    /// Replaces the active [`TuningConfig`] and pushes updated beam/channel parameters to the
    /// background MLX worker when attached.
    pub fn set_tuning_config(&mut self, tuning: TuningConfig) {
        self.tuning = tuning;
        #[cfg(feature = "neural-mlx")]
        if let Some(worker) = self.async_reranker.as_ref() {
            worker.set_search_config(tuning.beam, tuning.channel);
        }
    }

    /// Returns a point-in-time snapshot of [`RuntimeCountersSnapshot`].
    #[must_use]
    pub fn runtime_counters(&self) -> RuntimeCountersSnapshot {
        #[cfg(feature = "neural-mlx")]
        let tier2_changed = self
            .async_reranker
            .as_ref()
            .map_or(0, AsyncRerankHandle::tier2_changed_top1_count);
        #[cfg(not(feature = "neural-mlx"))]
        let tier2_changed = 0;
        self.counters.snapshot(tier2_changed)
    }

    /// Resets all runtime diagnostic counters (including the worker's Tier-2 counter).
    pub fn reset_runtime_counters(&self) {
        self.counters.reset();
        #[cfg(feature = "neural-mlx")]
        if let Some(worker) = self.async_reranker.as_ref() {
            worker.reset_tier2_counters();
        }
    }

    /// Initializes a full production engine backed by `app_support_dir` (`config.toml`,
    /// `user_store.db`, `dicts/*.imedict`, `packs/*.imepack`, `neural/`) and optional
    /// `bundle_resources_dir/core.imedict`.
    ///
    /// # Errors
    ///
    /// Returns [`EngineError`] if creating `app_support_dir` fails. Individual corrupt optional
    /// assets degrade gracefully without crashing the IME.
    pub fn with_data_dir(
        app_support_dir: &Path,
        bundle_resources_dir: Option<&Path>,
    ) -> Result<Self, EngineError> {
        std::fs::create_dir_all(app_support_dir)?;
        std::fs::create_dir_all(app_support_dir.join("dicts"))?;
        std::fs::create_dir_all(app_support_dir.join("packs"))?;

        let config =
            ChimeConfig::load_or_init(&app_support_dir.join("config.toml")).unwrap_or_default();
        let user_store =
            UserStore::open_sqlite(&app_support_dir.join("user_store.db")).unwrap_or_default();

        let mut engine = Self {
            app_support_dir: Some(app_support_dir.to_path_buf()),
            bundle_resources_dir: bundle_resources_dir.map(Path::to_path_buf),
            config,
            lexicon: Lexicon::with_builtin_seed(),
            user_store,
            variant_normalizer: VariantNormalizer::with_builtin_rules(),
            decoder: LatticeDecoder::new(),
            #[cfg(feature = "neural-mlx")]
            async_reranker: None,
            #[cfg(feature = "neural-mlx")]
            async_wake_cb: AsyncWakeSlot::default(),
            installed_packs_count: 0,
            installed_packs_meta: Vec::new(),
            inline_english_mode: false,
            sessions: VecDeque::with_capacity(MAX_ACTIVE_SESSIONS),
            next_session_id: 1,
            entity_bus: EntityContextBus::new(),
            tuning: TuningConfig::load_from_env(),
            counters: RuntimeCounters::default(),
        };
        engine.reload_assets();
        let now_secs = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_secs());
        let _ = engine.consolidate_personal_entities(now_secs, false);
        Ok(engine)
    }

    /// Hot-reloads `config.toml`, mounted `.imedict` dictionaries, `.imepack` cartridges,
    /// `macOS` text replacements, and Stage-2 neural model + `Multi-LoRA` sidecar adapters!
    #[allow(clippy::too_many_lines)]
    pub fn reload_assets(&mut self) {
        if let Some(dir) = &self.app_support_dir
            && let Ok(cfg) = ChimeConfig::load_or_init(&dir.join("config.toml"))
        {
            self.config = cfg;
        }

        let core_dict_path = self
            .bundle_resources_dir
            .as_ref()
            .map(|r| r.join("core.imedict"))
            .filter(|p| p.exists());
        let mut lex = if core_dict_path.is_some() {
            Lexicon::with_core_grammar()
        } else {
            Lexicon::with_builtin_seed()
        };
        if let Some(core_path) = core_dict_path {
            let _ = lex.mount_compiled_mmap(&core_path);
        }
        #[cfg(feature = "neural-mlx")]
        let mut lora_specs: Vec<LoraMountSpec> = Vec::new();
        self.installed_packs_count = 0;
        self.installed_packs_meta.clear();

        if let Some(dir) = &self.app_support_dir {
            self.variant_normalizer =
                VariantNormalizer::load_with_user_file(Some(&dir.join("variants.tsv")));
            let dicts_dir = dir.join("dicts");
            if let Ok(entries) = std::fs::read_dir(&dicts_dir) {
                let mut paths: Vec<PathBuf> = entries
                    .filter_map(Result::ok)
                    .map(|e| e.path())
                    .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("imedict"))
                    .collect();
                paths.sort();
                for path in paths {
                    let _ = lex.mount_user_compiled_mmap(&path);
                }
            }

            let packs = discover_installed_packs(dir);
            self.installed_packs_count = packs.len();
            for pack in packs {
                let eff_id = pack.manifest.effective_id();
                self.installed_packs_meta.push(InstalledPackSummary {
                    id: eff_id.clone(),
                    name: pack.manifest.name.clone(),
                    version: pack.manifest.version.clone(),
                    has_lora: pack.lora_path.is_some(),
                });
                if let Some(dp) = pack.dict_path {
                    let _ = lex.mount_compiled_mmap(&dp);
                }
                #[cfg(feature = "neural-mlx")]
                if let Some(lp) = pack.lora_path {
                    lora_specs.push(LoraMountSpec {
                        id: eff_id,
                        path: lp,
                        scale: pack.manifest.lora_scale,
                        routing: pack.manifest.routing,
                    });
                }
            }

            // Opportunistically import macOS System Text Replacements if readable.
            if let Some(home) = std::env::var_os("HOME") {
                let tr_db =
                    PathBuf::from(home).join("Library/KeyboardServices/TextReplacements.db");
                if tr_db.exists() {
                    let _ = import_macos_text_replacements(&tr_db, &mut lex);
                }
            }

            #[cfg(feature = "neural-mlx")]
            {
                let user_neural_dir = dir.join("neural");
                let bundle_neural_dir =
                    self.bundle_resources_dir.as_ref().map(|r| r.join("neural"));
                let chosen_neural = if user_neural_dir.join("model.safetensors").exists() {
                    Some(user_neural_dir)
                } else {
                    bundle_neural_dir.filter(|b| b.join("model.safetensors").exists())
                };
                // Drop the previous Metal GPU worker BEFORE loading the replacement so peak RSS
                // during asset hot-reload never holds two resident model copies (`clade:RFC-64`
                // M4.5).
                self.decoder.set_reranker(None);
                self.async_reranker = None;
                if let Some(n_dir) = chosen_neural
                    && let Ok(worker) =
                        AsyncRerankHandle::spawn_from_dir_with_loras(&n_dir, lora_specs)
                {
                    worker.set_search_config(self.tuning.beam, self.tuning.channel);
                    worker.set_wake_callback(self.async_wake_cb.0.clone());
                    // When Route A constrained autoregressive beam decoding is available, Stage-1
                    // stays 100% pure CPU (<0.3ms) instead of firing a redundant synchronous
                    // 12-layer midpoint MLX forward pass right before Route A!
                    if worker.has_constrained_decoder() {
                        self.decoder.set_reranker(None);
                    } else {
                        self.decoder
                            .set_reranker(Some(Box::new(MidpointPrefixAdapter {
                                worker: worker.clone(),
                            })));
                    }
                    self.async_reranker = Some(worker);
                    self.sync_tier2_worker();
                }
            }
            #[cfg(not(feature = "neural-mlx"))]
            {
                self.decoder.set_reranker(None);
            }
        }
        self.lexicon = lex;
    }

    fn resolve_tier2_dir(&self, cfg: &ChimeConfig) -> Option<PathBuf> {
        let configured = cfg.tier2_model_dir.trim();
        let candidate = if configured.is_empty() {
            self.app_support_dir
                .as_ref()
                .map(|d| d.join("models/tier2"))
        } else if let Some(rest) = configured.strip_prefix("~/") {
            std::env::var_os("HOME")
                .map(PathBuf::from)
                .map(|h| h.join(rest))
        } else {
            Some(PathBuf::from(configured))
        }?;
        if candidate.join("config.json").is_file()
            && candidate.join("vocab.json").is_file()
            && candidate.join("merges.txt").is_file()
        {
            Some(candidate)
        } else {
            None
        }
    }

    #[cfg(feature = "neural-mlx")]
    fn sync_tier2_worker(&self) {
        let Some(worker) = &self.async_reranker else {
            return;
        };
        let t2_cfg = Tier2Config {
            margin_threshold: self.config.tier2_margin_threshold,
            alpha: self.config.tier2_alpha,
            ..Tier2Config::default()
        };
        let target_dir = if self.config.tier2_enabled {
            self.resolve_tier2_dir(&self.config)
        } else {
            None
        };
        worker.configure_tier2_async(target_dir.as_deref(), t2_cfg);
    }

    #[cfg(not(feature = "neural-mlx"))]
    #[allow(clippy::unused_self)]
    const fn sync_tier2_worker(&self) {}

    /// Updates the runtime configuration and persists it if `app_support_dir` is configured.
    ///
    /// # Errors
    ///
    /// Returns [`EngineError::Config`] if saving `config.toml` fails.
    pub fn update_config(&mut self, config: ChimeConfig) -> Result<(), EngineError> {
        let tier2_changed = self.config.tier2_enabled != config.tier2_enabled
            || self.config.tier2_model_dir != config.tier2_model_dir
            || (self.config.tier2_margin_threshold - config.tier2_margin_threshold).abs() > 1e-4
            || (self.config.tier2_alpha - config.tier2_alpha).abs() > 1e-4;
        if let Some(dir) = &self.app_support_dir {
            config.save(&dir.join("config.toml"))?;
        }
        self.config = config;
        if tier2_changed {
            self.sync_tier2_worker();
        }
        Ok(())
    }

    /// Borrows the current [`ChimeConfig`].
    #[must_use]
    pub const fn config(&self) -> &ChimeConfig {
        &self.config
    }

    /// Returns a live status snapshot for UI diagnostics.
    #[must_use]
    pub fn status(&self) -> EngineStatus {
        let detected_t2 = self
            .resolve_tier2_dir(&self.config)
            .map_or_default(|p| p.display().to_string());
        #[cfg(feature = "neural-mlx")]
        let (neural_loaded, tier2_loaded, active_loras) = (
            self.async_reranker.is_some(),
            self.async_reranker
                .as_ref()
                .is_some_and(AsyncRerankHandle::has_tier2),
            self.async_reranker
                .as_ref()
                .map_or(0, AsyncRerankHandle::lora_count),
        );
        #[cfg(not(feature = "neural-mlx"))]
        let (neural_loaded, tier2_loaded, active_loras) = (false, false, 0);

        EngineStatus {
            scheme: self.config.scheme,
            pinyin_keys: self.lexicon.pinyin_key_count(),
            word_entries: self.lexicon.total_word_entries(),
            learned_habits: self.user_store.habit_count(),
            neural_loaded,
            tier2_loaded,
            tier2_model_dir: detected_t2,
            installed_packs: self.installed_packs_count,
            active_loras,
            pack_details: self.installed_packs_meta.clone(),
        }
    }

    /// Flushes transient caches, shrinks inactive session buffers, and trims `SQLite` page caches
    /// in response to OS memory pressure (essential for iOS keyboard extension Jetsam headroom).
    pub fn handle_memory_warning(&mut self) {
        while self.sessions.len() > 2 {
            self.sessions.pop_front();
        }
        for sess in &mut self.sessions {
            sess.composing.trim_memory();
            sess.english.trim_memory();
        }
        self.entity_bus.trim_memory();
        self.user_store.trim_memory();
        #[cfg(feature = "neural-mlx")]
        if let Some(worker) = &self.async_reranker {
            worker.trim_memory();
        }
    }

    /// Removes an installed `.imepack` cartridge directory by slug (`packs/<slug>.imepack`) and
    /// hot-reloads active lexicons and `LoRA` adapters.
    pub fn remove_installed_pack(&mut self, pack_id: &str) -> bool {
        let slug = pack_id.trim();
        if slug.is_empty()
            || !slug
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
        {
            return false;
        }
        let Some(dir) = &self.app_support_dir else {
            return false;
        };
        let target = dir.join("packs").join(format!("{slug}.imepack"));
        if !target.exists() {
            return false;
        }
        if std::fs::remove_dir_all(&target).is_ok() {
            self.reload_assets();
            true
        } else {
            false
        }
    }

    /// Imports a user-selected file (`.scel`, `.bdict`, `.dict.yaml`, `.tsv`, `.imedict`,
    /// `.imepack` dir, or `.imepack.zip` archive), compiles/extracts it into `app_support_dir`, and
    /// hot-mounts immediately!
    ///
    /// # Errors
    ///
    /// Returns [`EngineError`] if parsing or writing the imported asset fails.
    pub fn import_external_asset(&mut self, path: &Path) -> Result<usize, EngineError> {
        let support_dir = self
            .app_support_dir
            .clone()
            .unwrap_or_else(std::env::temp_dir);
        let dicts_dir = support_dir.join("dicts");
        std::fs::create_dir_all(&dicts_dir)?;

        let ext = path
            .extension()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();

        if (path.is_dir() && path.join("manifest.json").exists()) || ext == "zip" {
            let manifest = install_imepack_dir(path, &support_dir)?;
            self.reload_assets();
            return Ok(usize::from(manifest.has_dictionary)
                + usize::from(manifest.has_lora)
                + usize::from(manifest.has_safetensors));
        }
        if ext == "imedict" {
            let stem = path
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("custom.imedict");
            let dst = dicts_dir.join(stem);
            if path != dst {
                std::fs::copy(path, &dst)?;
            }
            self.lexicon.mount_user_compiled_mmap(&dst)?;
            return Ok(1);
        }
        if ext == "chimesync" {
            let raw = std::fs::read(path)?;
            let text = decode_dict_text_bytes(&raw);
            let snapshot: UserSyncSnapshot = serde_json::from_str(&text).map_err(|e| {
                std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    format!("invalid .chimesync snapshot: {e}"),
                )
            })?;
            let report = self.import_user_sync_snapshot(snapshot).map_err(|e| {
                std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    format!("failed to merge .chimesync snapshot: {e}"),
                )
            })?;
            return Ok(report.habits_merged
                + report.bigrams_merged
                + report.app_affinity_merged
                + report.negative_feedback_merged);
        }

        let mut imported_lex = Lexicon::new();
        let stats = if ext == "scel" {
            parse_scel_bytes(&std::fs::read(path)?, &mut imported_lex)?
        } else if ext == "bdict" {
            parse_bdict_bytes(&std::fs::read(path)?, &mut imported_lex)?
        } else {
            let bytes = std::fs::read(path)?;
            let text = decode_dict_text_bytes(&bytes);
            let lower_path = path.to_string_lossy().to_ascii_lowercase();
            let looks_like_rime_yaml = ext == "yaml"
                || ext == "yml"
                || lower_path.ends_with(".dict.yaml")
                || text
                    .lines()
                    .map(|l| l.trim_start_matches('\u{FEFF}').trim())
                    .find(|l| !l.is_empty() && !l.starts_with('#'))
                    .is_some_and(|first| first == "---");
            if looks_like_rime_yaml {
                parse_rime_dict_yaml(&text, &mut imported_lex)
            } else {
                parse_tsv_dict(&text, &mut imported_lex)
            }
        };

        if stats.imported_entries > 0 {
            let stem = path
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("imported")
                .trim_end_matches(".dict");
            let out_path = dicts_dir.join(format!("{stem}.imedict"));
            let builder = CompiledDictBuilder::from_lexicon(&imported_lex);
            builder.write_to_file(&out_path)?;
            self.lexicon.mount_user_compiled_mmap(&out_path)?;
        }
        Ok(stats.imported_entries)
    }

    /// Borrows the underlying [`Lexicon`] mutably.
    pub fn lexicon_mut(&mut self) -> &mut Lexicon {
        &mut self.lexicon
    }

    /// Borrows the underlying [`Lexicon`].
    #[must_use]
    pub const fn lexicon(&self) -> &Lexicon {
        &self.lexicon
    }

    /// Borrows the underlying [`UserStore`].
    #[must_use]
    pub const fn user_store(&self) -> &UserStore {
        &self.user_store
    }

    /// Clears all learned personal word habits and negative feedback overrides from RAM and
    /// `SQLite`.
    pub fn clear_user_habits(&mut self) {
        self.user_store.clear_all();
    }

    /// Exports a portable, privacy-safe `.chimesync` snapshot of personal word habits, bigrams,
    /// app affinities, and negative overrides.
    #[must_use]
    pub fn export_user_sync_snapshot(&self) -> chime_lexicon::UserSyncSnapshot {
        self.user_store.export_sync_snapshot()
    }

    /// Performs an idempotent incremental merge of a `.chimesync` snapshot into both RAM and
    /// `SQLite` WAL storage.
    ///
    /// # Errors
    ///
    /// Returns an error message string if the `SQLite` merge transaction fails.
    pub fn import_user_sync_snapshot(
        &mut self,
        snapshot: chime_lexicon::UserSyncSnapshot,
    ) -> Result<chime_lexicon::UserSyncImportReport, String> {
        self.user_store
            .import_sync_snapshot(snapshot)
            .map_err(|e| e.to_string())
    }

    /// Reloads personal language habits from `SQLite` (used on iOS when `Chime.app` imports a
    /// `.chimesync` snapshot into the shared App Group DB while `ChimeKeyboard.appex` is live).
    ///
    /// # Errors
    ///
    /// Returns an error message string if reloading from `SQLite` fails.
    pub fn reload_user_habits(&mut self) -> Result<(), String> {
        self.user_store.reload_from_db().map_err(|e| e.to_string())
    }

    /// Runs local daily proper-noun consolidation across verified personal habits, manual repairs,
    /// negative feedback, and cross-app affinity (`clade:RFC-119`), persisting into
    /// `consolidated_entities` and refreshing RAM caches (`< 30 ms`).
    pub fn consolidate_personal_entities(
        &mut self,
        now_secs: u64,
        force: bool,
    ) -> chime_lexicon::EntityConsolidationReport {
        self.user_store
            .consolidate_entities_with_lexicon(Some(&self.lexicon), now_secs, force)
    }

    /// Runs the full `RFC-121` Nightly Personalization Flywheel (Stage 0 implicit edit mining +
    /// optional resident 1.7B review -> Stage 1 personal confusion graph, L2-anchored keyboard
    /// reranker head, and pure-Metal `BI-12L` Micro-LoRA -> Stage 3 60-case canary + personal
    /// holdout dual-gate -> atomic promotion).
    pub fn run_nightly_evolution(
        &mut self,
        opts: &evolution::NightlyEvolutionOptions,
    ) -> chime_lexicon::DailyEvolutionReport {
        let app_dir = self.app_support_dir.clone();
        let report = evolution::run_nightly_evolution(
            &mut self.user_store,
            &self.lexicon,
            app_dir.as_deref(),
            opts,
            None,
        );
        if report.promoted && report.lora_trained {
            self.reload_assets();
        }
        report
    }

    /// Returns the most recent `limit` local daily evolution reports (newest first).
    #[must_use]
    pub fn recent_evolution_reports(
        &self,
        limit: usize,
    ) -> Vec<chime_lexicon::DailyEvolutionReport> {
        self.user_store.recent_evolution_reports(limit)
    }

    /// Returns all persisted personal acoustic/spelling confusion mappings (`clade:RFC-121`).
    #[must_use]
    pub fn personal_confusions(&self) -> &[chime_lexicon::PersonalConfusionEntry] {
        self.user_store.personal_confusions()
    }

    /// Manually adds or strengthens a personal acoustic confusion mapping (`slip -> canonical`).
    pub fn upsert_personal_confusion(
        &mut self,
        slip: &str,
        canonical: &str,
        confirm_count: u32,
        now_secs: u64,
    ) -> bool {
        self.user_store.upsert_personal_confusion(
            slip,
            canonical,
            "manual",
            "manual",
            now_secs,
            confirm_count,
        )
    }

    /// Enables or disables one personal confusion mapping without deleting it.
    pub fn set_personal_confusion_enabled(&mut self, slip: &str, enabled: bool) -> bool {
        self.user_store
            .set_personal_confusion_enabled(slip, enabled)
    }

    /// Permanently deletes one personal confusion mapping.
    pub fn delete_personal_confusion(&mut self, slip: &str) -> bool {
        self.user_store.delete_personal_confusion(slip)
    }

    /// Atomically rolls back the last nightly personalization promotion (confusion map, personal
    /// reranker head, and `personal-daily.imepack`).
    pub fn rollback_personalization(&mut self) -> bool {
        let db_ok = self.user_store.rollback_personalization_snapshot();
        let pack_ok = evolution::rollback_personal_daily_pack(self.app_support_dir.as_deref());
        if pack_ok {
            self.reload_assets();
        }
        db_ok || pack_ok
    }

    /// Resets all `RFC-121` personal evolution artifacts (confusion map, personal reranker head,
    /// daily evolution reports, and `personal-daily.imepack`).
    pub fn reset_personalization(&mut self) {
        self.user_store.reset_personalization();
        evolution::remove_personal_daily_pack(self.app_support_dir.as_deref());
        self.reload_assets();
    }

    /// Allocates a lightweight `session_id`, evicting the oldest session if over
    /// `MAX_ACTIVE_SESSIONS`.
    pub fn create_session(&mut self, app_bundle_id: impl Into<String>) -> u64 {
        let id = self.next_session_id;
        self.next_session_id = self.next_session_id.saturating_add(1);
        if self.sessions.len() >= MAX_ACTIVE_SESSIONS {
            self.sessions.pop_front();
        }
        let mut sess = InputSession::new(SessionId(id), app_bundle_id.into());
        sess.inline_english_mode = self.inline_english_mode;
        self.sessions.push_back(sess);
        id
    }

    /// Destroys a session when `deactivateServer` fires on `macOS`.
    pub fn destroy_session(&mut self, session_id: u64) {
        let sid = SessionId(session_id);
        self.sessions.retain(|s| s.id != sid);
    }

    /// Resets any active preedit buffer in `session_id`.
    pub fn reset_session(&mut self, session_id: u64) {
        #[cfg(feature = "neural-mlx")]
        if let Some(worker) = &self.async_reranker {
            worker.cancel_in_flight_route_a();
        }
        let sid = SessionId(session_id);
        if let Some(sess) = self.sessions.iter_mut().find(|s| s.id == sid) {
            sess.clear_composing();
            sess.clear_en_tracking();
            sess.ghost.clear();
        }
    }

    /// Handles `IMKInputController.commitComposition(_:)`: clears active preedit ONLY when
    /// composing, preserving any post-commit `ghost_suggestion` (`⇥ 联想`) so `一路 Tab` works!
    pub fn commit_composition_if_active(&mut self, session_id: u64) -> EngineResponse {
        let Some(idx) = self.touch_session(session_id) else {
            return EngineResponse::default();
        };
        if self.sessions[idx].is_composing() {
            self.sessions[idx].clear_composing();
        }
        self.build_snapshot(idx, false, String::new())
    }

    /// Synchronizes the session's sliding context window (`left_context`, up to 128 chars) with
    /// real surrounding document text observed via `IMKTextInput.attributedSubstring` when idle.
    /// Passing an empty string explicitly clears stale `left_context` (e.g., cursor at start of
    /// field/line or after `Cmd+A/V/X/Z`) so Pangu auto-spacing never fires against stale CJK.
    pub fn sync_surrounding_context(&mut self, session_id: u64, surrounding_left: &str) {
        self.sync_surrounding_context_with_right(session_id, surrounding_left, "");
    }

    /// Extended surrounding-context sync that also captures up to 32 characters immediately after
    /// the cursor (`surrounding_right`, `clade:RFC-64` M2.6) so mid-line insertion switches Route A
    /// to [`ScoringMode::OpenContextual`].
    pub fn sync_surrounding_context_with_right(
        &mut self,
        session_id: u64,
        surrounding_left: &str,
        surrounding_right: &str,
    ) {
        let sid = SessionId(session_id);
        let app_id = self
            .sessions
            .iter()
            .find(|s| s.id == sid)
            .map_or_default(|s| s.app_bundle_id.clone());
        if let Some(sess) = self.sessions.iter_mut().find(|s| s.id == sid)
            && !sess.is_composing()
            && sess
                .context
                .sync_surrounding(surrounding_left, surrounding_right)
        {
            sess.clear_en_tracking();
        }
        if !surrounding_left.is_empty() {
            let combined = if surrounding_right.is_empty() {
                surrounding_left.to_string()
            } else {
                format!("{surrounding_left}{surrounding_right}")
            };
            let _ = self.ingest_live_context_text_for_app(&combined, &app_id);
        }
    }

    /// Ingests sanitized, RAM-only entities from live macOS screen context (active window title,
    /// focused document text, or newly updated non-secret clipboard snippet) into the shared
    /// cross-modal entity bus feeding BOTH Keyboard (Stage-1 + Route A) and Voice (`PhoneticRAG`).
    /// Automatically scopes passive captures to the currently active session's app bundle ID so
    /// stale prose from one app never hijacks Pass 1 acoustics in another app.
    pub fn ingest_live_context_text(&mut self, raw_text: &str) -> usize {
        let active_app_id = self
            .sessions
            .back()
            .map_or_default(|s| s.app_bundle_id.clone());
        self.ingest_live_context_text_for_app(raw_text, &active_app_id)
    }

    /// App-scoped variant of [`Self::ingest_live_context_text`].
    ///
    /// Also runs the zero-prompt Post-Voice In-Field Manual Edit Observer (`clade:RFC-121`): if
    /// the user manually edited a recently committed voice utterance in-place (e.g. changing
    /// `"face one, face two"` to `"phase 1, phase 2"` using English typing or arrow keys), the
    /// exact diff is recorded as `user_manual_edit`, promoted immediately to
    /// `personal_confusion_map` (`confirm_count = 2` + automatic `<word> <n>` template), and
    /// pushed into the same-session live entity bus.
    pub fn ingest_live_context_text_for_app(
        &mut self,
        raw_text: &str,
        app_bundle_id: &str,
    ) -> usize {
        let trimmed = raw_text.trim();
        if trimmed.is_empty() || sanitize::is_sensitive_or_secret_text(trimmed) {
            return 0;
        }
        let now_secs = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_secs());
        self.observe_in_field_manual_edits(trimmed, app_bundle_id, now_secs);

        let extracted = voice_bridge::extract_surrounding_entities(&self.lexicon, trimmed, 24);
        let mut count = 0usize;
        for surface in extracted {
            if self.promote_live_entity_scoped(&surface, app_bundle_id, false) {
                count += 1;
            }
        }
        count
    }

    /// Detects in-place manual user edits of a recently committed voice utterance (`<= 90 s`)
    /// directly from live `AXValue` / `IMKTextInput` text snapshots, capturing English retypes,
    /// cursor back-edits, and multi-word phrase fixes (`face one -> phase 1`, `F C -> RFC`)
    /// immediately on the first correction.
    fn observe_in_field_manual_edits(
        &mut self,
        observed_field: &str,
        app_bundle_id: &str,
        now_secs: u64,
    ) {
        let mut candidates: Vec<(usize, i64, String, String)> = Vec::new();
        for (idx, sess) in self.sessions.iter().enumerate() {
            if !app_bundle_id.is_empty()
                && !sess.app_bundle_id.is_empty()
                && sess.app_bundle_id != app_bundle_id
            {
                continue;
            }
            let Some((voice_text, voice_ts)) = sess.voice.last_voice_commit.as_ref() else {
                continue;
            };
            if now_secs > 0 && now_secs.saturating_sub(*voice_ts) > 90 {
                continue;
            }
            for (old_span, new_span) in
                chime_lexicon::extract_in_field_manual_edits(voice_text, observed_field)
            {
                let slip_norm = chime_lexicon::normalize_confusion_slip(&old_span);
                let already_seen = sess.voice.observed_voice_edits.iter().any(|(vid, s, c)| {
                    *vid == sess.voice.last_voice_log_id && s == &slip_norm && c == &new_span
                });
                if !already_seen {
                    candidates.push((idx, sess.voice.last_voice_log_id, old_span, new_span));
                }
            }
        }
        if candidates.is_empty() {
            return;
        }
        let now_ms = now_secs.saturating_mul(1000);
        for (sess_idx, voice_log_id, old_span, new_span) in candidates {
            let slip_norm = chime_lexicon::normalize_confusion_slip(&old_span);
            if let Some(sess) = self.sessions.get_mut(sess_idx) {
                sess.voice
                    .observed_voice_edits
                    .push((voice_log_id, slip_norm, new_span.clone()));
                if sess.voice.observed_voice_edits.len() > 32 {
                    let drop_n = sess.voice.observed_voice_edits.len() - 32;
                    sess.voice.observed_voice_edits.drain(..drop_n);
                }
            }
            self.user_store.record_timeline_event(
                now_ms,
                "user_manual_edit",
                app_bundle_id,
                &new_span,
                &old_span,
                &new_span,
                voice_log_id,
            );
            // Gold-standard explicit user edit: confirm_count = 2 so the very next utterance
            // immediately benefits without forcing a second manual fix.
            let _ = self.user_store.upsert_personal_confusion(
                &old_span,
                &new_span,
                app_bundle_id,
                "user_manual_edit",
                now_secs,
                2,
            );
            if let Some((tpl_slip, tpl_canon)) =
                chime_lexicon::synthesize_numeral_slot_template(&old_span, &new_span)
            {
                let _ = self.user_store.upsert_personal_confusion(
                    &tpl_slip,
                    &tpl_canon,
                    app_bundle_id,
                    "user_manual_edit_template",
                    now_secs,
                    2,
                );
            }
            let _ = self.promote_live_entity(&new_span);
        }
    }

    /// Clears all RAM-only live screen/clipboard entities immediately.
    pub fn clear_live_context(&mut self) {
        self.entity_bus.clear_live();
    }

    /// Returns currently active (within 10-min TTL) live screen/clipboard & 1-correction entities
    /// across all apps, newest first (used by Keyboard Stage-1/Route A and Pass 2 Phonetic RAG).
    #[must_use]
    pub fn active_live_entities(&self) -> Vec<String> {
        self.entity_bus.active_live_entities()
    }

    /// Returns live entities scoped to `app_bundle_id` plus explicit cross-app user corrections
    /// (`EntityScope::Global`), newest first.
    #[must_use]
    pub(crate) fn active_live_entities_for_app(&self, app_bundle_id: &str) -> Vec<String> {
        self.entity_bus.active_live_entities_for_app(app_bundle_id)
    }

    /// Promotes an explicit user correction or verified entity globally across apps.
    pub(crate) fn promote_live_entity(&mut self, surface: &str) -> bool {
        self.entity_bus
            .promote_live(&self.lexicon, surface, EntityScope::Global, true)
    }

    pub(crate) fn promote_live_entity_scoped(
        &mut self,
        surface: &str,
        app_bundle_id: &str,
        is_explicit_correction: bool,
    ) -> bool {
        self.entity_bus.promote_live(
            &self.lexicon,
            surface,
            EntityScope::from_bundle_id(app_bundle_id),
            is_explicit_correction,
        )
    }

    /// Toggles Chinese full-width (`。，`) vs ASCII (`.,`) punctuation, persisting to
    /// `config.toml`.
    pub fn toggle_punctuation(&mut self, session_id: u64) -> EngineResponse {
        self.config.chinese_punctuation = !self.config.chinese_punctuation;
        if let Some(dir) = &self.app_support_dir {
            let _ = self.config.save(&dir.join("config.toml"));
        }
        let Some(idx) = self.touch_session(session_id) else {
            return EngineResponse {
                handled: true,
                chinese_punctuation: self.config.chinese_punctuation,
                candidate_layout: self.config.candidate_layout,
                candidate_font_size: self.config.candidate_font_size,
                show_status_toast: self.config.show_status_toast,
                ..EngineResponse::default()
            };
        };
        self.build_snapshot(idx, true, String::new())
    }

    /// Toggles automatic half-width Pangu spacing around English & numbers, persisting to
    /// `config.toml`.
    pub fn toggle_pangu_spacing(&mut self, session_id: u64) -> EngineResponse {
        self.config.pangu_spacing = !self.config.pangu_spacing;
        if let Some(dir) = &self.app_support_dir {
            let _ = self.config.save(&dir.join("config.toml"));
        }
        let Some(idx) = self.touch_session(session_id) else {
            return EngineResponse {
                handled: true,
                chinese_punctuation: self.config.chinese_punctuation,
                candidate_layout: self.config.candidate_layout,
                candidate_font_size: self.config.candidate_font_size,
                show_status_toast: self.config.show_status_toast,
                ..EngineResponse::default()
            };
        };
        self.build_snapshot(idx, true, String::new())
    }

    /// Toggles the Doubao-style `5x5` expanded candidate grid (`grid_expanded`).
    pub fn toggle_grid_expanded(&mut self, session_id: u64) -> EngineResponse {
        let Some(idx) = self.touch_session(session_id) else {
            return EngineResponse::default();
        };
        if !self.sessions[idx].composing.all_candidates.is_empty() {
            self.sessions[idx].composing.grid_expanded =
                !self.sessions[idx].composing.grid_expanded;
        }
        self.build_snapshot(idx, true, String::new())
    }

    /// Toggles inline English mode on a clean modifier tap (or commits raw ASCII while staying in
    /// Chinese mode when `shift_commit_mode == CommitKeepChinese` during active preedit).
    pub fn toggle_inline_english(&mut self, session_id: u64) -> EngineResponse {
        let pangu = self.config.pangu_spacing;
        let shift_mode = self.config.shift_commit_mode;
        let Some(idx) = self.touch_session(session_id) else {
            self.inline_english_mode = !self.inline_english_mode;
            for s in &mut self.sessions {
                s.inline_english_mode = self.inline_english_mode;
            }
            return EngineResponse {
                handled: true,
                inline_english_mode: self.inline_english_mode,
                chinese_punctuation: self.config.chinese_punctuation,
                candidate_layout: self.config.candidate_layout,
                candidate_font_size: self.config.candidate_font_size,
                show_status_toast: self.config.show_status_toast,
                ..EngineResponse::default()
            };
        };
        let was_composing = self.sessions[idx].is_composing();
        if !(was_composing && shift_mode == ShiftCommitMode::CommitKeepChinese) {
            self.inline_english_mode = !self.inline_english_mode;
            for s in &mut self.sessions {
                s.inline_english_mode = self.inline_english_mode;
            }
        }
        let sess = &mut self.sessions[idx];
        sess.ghost.clear();
        sess.clear_en_tracking();
        let mut raw_commit = std::mem::take(&mut sess.composing.partial_prefix);
        raw_commit.push_str(&sess.composing.keys.take_raw());
        sess.clear_composing();
        let committed = apply_boundary_pangu_spacing(sess.context.left(), &raw_commit, pangu);
        if !committed.is_empty() {
            sess.record_emitted_text(&committed);
        }
        let gen_id = sess.composing.generation.raw();
        EngineResponse {
            handled: true,
            committed_text: committed,
            inline_english_mode: self.inline_english_mode,
            chinese_punctuation: self.config.chinese_punctuation,
            candidate_layout: self.config.candidate_layout,
            candidate_font_size: self.config.candidate_font_size,
            show_status_toast: self.config.show_status_toast
                && !(was_composing && shift_mode == ShiftCommitMode::CommitKeepChinese),
            generation_id: gen_id,
            ..EngineResponse::default()
        }
    }

    /// Returns `true` while an asynchronous Route A neural beam decode is still in flight for
    /// `session_id`'s current keystroke generation.
    #[cfg(not(feature = "neural-mlx"))]
    #[must_use]
    #[allow(clippy::unused_self)]
    pub const fn is_route_a_pending(&self, _session_id: u64) -> bool {
        false
    }

    /// Returns `true` when `session_id` has an in-flight asynchronous Route A or Phase-2 Tier-2
    /// decode for its current `generation_id` that macOS polling should keep awaiting
    /// (`clade:RFC-64` M1.3).
    #[must_use]
    pub fn has_pending_async_work(&self, session_id: u64) -> bool {
        #[cfg(feature = "neural-mlx")]
        {
            let sid = SessionId(session_id);
            self.sessions.iter().any(|s| {
                s.id == sid
                    && !s.composing.user_touched_candidates
                    && (s.composing.async_rerank.pending_route_a_gen
                        == Some(s.composing.generation)
                        || s.composing.async_rerank.pending_tier2_gen
                            == Some(s.composing.generation))
            })
        }
        #[cfg(not(feature = "neural-mlx"))]
        {
            let _ = session_id;
            false
        }
    }

    /// Polls completed asynchronous Stage-2 neural reranks and asynchronous Route A neural beam
    /// decodes, applying the Anti-Jitter Freeze Window before refreshing the candidate bar.
    #[cfg(not(feature = "neural-mlx"))]
    #[allow(clippy::unused_self)]
    pub const fn poll_async_rerank(&mut self, _session_id: u64) -> Option<EngineResponse> {
        None
    }

    /// Returns `true` while an asynchronous Route A neural beam decode is still in flight for
    /// `session_id`'s current keystroke generation.
    #[cfg(feature = "neural-mlx")]
    #[must_use]
    pub fn is_route_a_pending(&self, session_id: u64) -> bool {
        let sid = SessionId(session_id);
        self.sessions.iter().any(|s| {
            s.id == sid
                && s.composing.async_rerank.pending_route_a_gen == Some(s.composing.generation)
        })
    }

    /// Polls completed asynchronous Stage-2 neural reranks and asynchronous Route A neural beam
    /// decodes, applying the Anti-Jitter Freeze Window before refreshing the candidate bar.
    #[cfg(feature = "neural-mlx")]
    #[allow(clippy::too_many_lines)]
    pub fn poll_async_rerank(&mut self, session_id: u64) -> Option<EngineResponse> {
        let (results, route_a_results, ghost_results) = {
            let worker = self.async_reranker.as_ref()?;
            (
                worker.drain_results(),
                worker.drain_route_a_results(),
                worker.drain_ghost_results(),
            )
        };
        if results.is_empty() && route_a_results.is_empty() && ghost_results.is_empty() {
            return None;
        }

        let target_sid = SessionId(session_id);
        let mut updated_for_target = false;
        let freeze_ms = self.config.anti_jitter_ms;
        for res in results {
            let res_sid = SessionId(res.session_id);
            let res_gen = GenerationId(res.generation_id);
            let Some(sess) = self.sessions.iter_mut().find(|s| s.id == res_sid) else {
                continue;
            };
            // Drop stale reranks from earlier keystrokes, or freeze the entire bar once the user
            // has interacted with candidates, moved their cursor, picked a partial prefix, or
            // expanded the 5x5 grid (strict WYSIWYG lock!).
            if sess.composing.generation != res_gen
                || sess.composing.all_candidates.is_empty()
                || sess.composing.selected_global_idx != 0
                || sess.composing.grid_expanded
                || sess.composing.user_touched_candidates
                || !sess.composing.partial_prefix.is_empty()
            {
                continue;
            }
            let raw_buf = sess.composing.keys.as_str().to_string();
            let mut displayed = sess.composing.all_candidates.clone();
            emoji::strip_emoji_candidates(&mut displayed);
            datetime::strip_date_time_candidates(&mut displayed, &raw_buf);
            let mut rescored = displayed.clone();
            let best_non_comp = displayed
                .iter()
                .find(|c| c.consumed_bytes == raw_buf.len() && c.kind != MatchKind::Completion)
                .map_or(f32::NEG_INFINITY, |c| c.score);
            for (cand, bonus) in rescored
                .iter_mut()
                .filter(|c| {
                    c.consumed_bytes == raw_buf.len()
                        && c.kind != MatchKind::Completion
                        && c.score >= best_non_comp - 5.4
                })
                .take(10)
                .zip(res.bonus_scores)
            {
                cand.score += bonus;
            }
            let lead_full_count = rescored
                .iter()
                .take_while(|c| {
                    c.consumed_bytes == raw_buf.len()
                        && !(c.kind == MatchKind::CodeSwitch && c.text == raw_buf)
                })
                .count();
            let mut full_part = rescored[..lead_full_count].to_vec();
            let rest_part = rescored[lead_full_count..].to_vec();
            full_part.sort_by(|a, b| b.score.total_cmp(&a.score));
            full_part.extend(rest_part);

            sess.composing.all_candidates =
                apply_anti_jitter_freeze_window(&displayed, full_part, res.elapsed_ms, freeze_ms);
            Self::normalize_and_dedup_candidates_with(
                self.config.normalize_variants,
                &self.variant_normalizer,
                &mut sess.composing.all_candidates,
            );
            let is_dev = UserStore::is_developer_app(&sess.app_bundle_id);
            let now_dt_secs = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_secs());
            datetime::inject_date_time_candidates(
                &mut sess.composing.all_candidates,
                &raw_buf,
                now_dt_secs,
                self.config.date_time_shortcuts,
            );
            emoji::inject_emoji_and_kaomoji(
                &mut sess.composing.all_candidates,
                &raw_buf,
                emoji::EmojiSuggestionOptions {
                    emoji_enabled: self.config.emoji_suggestions,
                    kaomoji_enabled: self.config.kaomoji_suggestions,
                    suppress_in_ide: self.config.suppress_emoji_in_ide,
                    is_developer_app: is_dev,
                },
            );
            if res_sid == target_sid {
                updated_for_target = true;
            }
        }

        let now_epoch_secs = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_secs());
        for ra in route_a_results {
            let ra_sid = SessionId(ra.session_id);
            let ra_gen = GenerationId(ra.generation_id);
            let Some(pos) = self.sessions.iter().position(|s| s.id == ra_sid) else {
                continue;
            };
            if self.sessions[pos].composing.generation != ra_gen
                || self.sessions[pos].composing.all_candidates.is_empty()
                || ra.candidates.is_empty()
                || self.sessions[pos].composing.selected_global_idx != 0
                || self.sessions[pos].composing.grid_expanded
                || self.sessions[pos].composing.user_touched_candidates
                || !self.sessions[pos].composing.partial_prefix.is_empty()
            {
                if ra.is_tier2 {
                    self.counters.inc_tier2_dropped_stale();
                    if self.sessions[pos].composing.async_rerank.pending_tier2_gen == Some(ra_gen) {
                        self.sessions[pos].composing.async_rerank.pending_tier2_gen = None;
                    }
                }
                if self.sessions[pos]
                    .composing
                    .async_rerank
                    .pending_route_a_gen
                    == Some(ra_gen)
                {
                    self.sessions[pos]
                        .composing
                        .async_rerank
                        .pending_route_a_gen = None;
                }
                continue;
            }
            let app_bundle_id = self.sessions[pos].app_bundle_id.clone();
            let mut effective_left = self.sessions[pos].context.left().to_string();
            effective_left.push_str(&self.sessions[pos].composing.partial_prefix);
            let raw_clone = self.sessions[pos].composing.keys.as_str().to_string();
            let mut displayed = self.sessions[pos].composing.all_candidates.clone();
            emoji::strip_emoji_candidates(&mut displayed);
            datetime::strip_date_time_candidates(&mut displayed, &raw_clone);

            let merged = self.merge_route_a_candidates(
                &app_bundle_id,
                &effective_left,
                &raw_clone,
                now_epoch_secs,
                &displayed,
                ra.candidates,
            );
            let merged_top1 = merged.first().map(|c| c.text.clone());
            // Route A (`BI-12L` constrained neural beam) is the authoritative semantic decoder;
            // Stage-1 Frame-0 is only an instant 0.3 ms placeholder while Route A completes.
            self.sessions[pos]
                .composing
                .async_rerank
                .pending_route_a_gen = None;
            if ra.is_tier2 {
                self.sessions[pos].composing.async_rerank.pending_tier2_gen = None;
            }
            let exempt_freeze = self.tuning.timing.exempt_uninteracted_freeze
                && !self.sessions[pos].composing.user_touched_candidates;
            let final_cands = if exempt_freeze {
                self.counters.inc_freeze_exempted();
                merged
            } else {
                let route_a_freeze_ms = if displayed
                    .first()
                    .is_some_and(|c| c.kind == MatchKind::TypoCorrected)
                {
                    u64::MAX
                } else {
                    freeze_ms.max(self.tuning.timing.route_a_freeze_floor_ms)
                };
                apply_anti_jitter_freeze_window(
                    &displayed,
                    merged,
                    ra.elapsed_ms,
                    route_a_freeze_ms,
                )
            };
            let final_top1 = final_cands.first().map(|c| c.text.as_str());
            let top1_was_frozen = merged_top1.as_deref().is_some()
                && final_top1 != merged_top1.as_deref()
                && displayed.first().map(|c| c.text.as_str()) == final_top1;
            if top1_was_frozen {
                self.counters.inc_freeze_triggered();
                if ra.is_tier2 {
                    self.counters.inc_tier2_dropped_frozen();
                }
            } else if ra.is_tier2 {
                self.counters.inc_tier2_displayed();
            } else {
                self.counters.inc_route_a_delivered();
            }
            self.sessions[pos].composing.all_candidates = final_cands;
            self.normalize_and_dedup_candidates(pos);
            self.apply_emoji_suggestions(pos);
            if ra_sid == target_sid {
                updated_for_target = true;
            }
        }

        for ghost in ghost_results {
            let ghost_sid = SessionId(ghost.session_id);
            let ghost_gen = GenerationId(ghost.generation_id);
            let Some(pos) = self.sessions.iter().position(|s| s.id == ghost_sid) else {
                continue;
            };
            let sess = &mut self.sessions[pos];
            if sess.composing.generation != ghost_gen
                || sess.is_composing()
                || sess.ghost.dismissed
                || sess.ghost.suggestion.is_some()
            {
                continue;
            }
            sess.ghost.suggestion = Some(ghost.ghost_text);
            if ghost_sid == target_sid {
                updated_for_target = true;
            }
        }

        if updated_for_target {
            let pos = self.sessions.iter().position(|s| s.id == target_sid)?;
            Some(self.build_snapshot(pos, true, String::new()))
        } else {
            None
        }
    }

    /// Re-decodes an active composing session using an external synchronous [`NeuralReranker`]
    /// (such as iOS `CoreMLMicroReranker` on Apple Neural Engine) to enable mid-sentence
    /// open-prefix beam guidance, full-sentence neural scoring, and conservative `{的, 地, 得}`
    /// grammatical particle polish on Top-1 (`RES-150 Wave 11c`).
    ///
    /// Returns `None` if `session_id` is missing, `generation_id` is stale, `raw_buffer` is empty,
    /// the user has already moved the highlight cursor or expanded the grid (PM-24 WYSIWYG lock),
    /// or `inline_english_mode` is active.
    pub fn rescore_session_with_external_reranker(
        &mut self,
        session_id: u64,
        generation_id: u64,
        reranker: &Arc<dyn NeuralReranker>,
        now_epoch_secs: u64,
    ) -> Option<EngineResponse> {
        #[derive(Debug)]
        struct ArcRerankerAdapter(Arc<dyn NeuralReranker>);
        impl NeuralReranker for ArcRerankerAdapter {
            fn score_batch(
                &self,
                left_context: &str,
                app_bundle_id: &str,
                candidates: &[Candidate],
            ) -> Vec<f32> {
                self.0.score_batch(left_context, app_bundle_id, candidates)
            }

            fn score_open_prefix_batch(
                &self,
                left_context: &str,
                app_bundle_id: &str,
                candidates: &[Candidate],
            ) -> Vec<f32> {
                self.0
                    .score_open_prefix_batch(left_context, app_bundle_id, candidates)
            }

            fn score_contextual_open_batch(
                &self,
                left_context: &str,
                app_bundle_id: &str,
                candidates: &[Candidate],
            ) -> Vec<f32> {
                self.0
                    .score_contextual_open_batch(left_context, app_bundle_id, candidates)
            }
        }

        let sid = SessionId(session_id);
        let target_gen = GenerationId(generation_id);
        let idx = self.sessions.iter().position(|s| s.id == sid)?;
        if self.inline_english_mode
            || self.sessions[idx].composing.generation != target_gen
            || self.sessions[idx].composing.keys.is_empty()
            || self.sessions[idx].composing.all_candidates.is_empty()
            || self.sessions[idx].composing.selected_global_idx != 0
            || self.sessions[idx].composing.grid_expanded
        {
            return None;
        }

        let raw_clone = self.sessions[idx].composing.keys.as_str().to_string();
        let app_clone = self.sessions[idx].app_bundle_id.clone();
        let effective_left = self.effective_left_context(idx);
        let touch_hints_clone = self.sessions[idx].composing.keys.hints().to_vec();
        let ctx = DecodeContext {
            left_context: &effective_left,
            app_bundle_id: &app_clone,
            scheme: self.config.scheme,
            fuzzy: self.config.fuzzy,
            pangu_spacing: self.config.pangu_spacing,
            uppercase_triggers_english: self.config.uppercase_triggers_english,
            english_auto_correct: self.config.english_auto_correct,
            now_epoch_secs,
            touch_hints: &touch_hints_clone,
            single_initial: self.config.single_letter_shortcuts,
        };

        let guided_decoder =
            LatticeDecoder::new().with_reranker(Box::new(ArcRerankerAdapter(Arc::clone(reranker))));
        let mut cands = guided_decoder.decode(&raw_clone, &self.lexicon, &self.user_store, &ctx);
        if cands.is_empty() {
            return None;
        }

        Self::polish_top_candidate_de_particles(
            &effective_left,
            &app_clone,
            reranker.as_ref(),
            &mut cands,
        );

        self.sessions[idx].composing.all_candidates = cands;
        self.normalize_and_dedup_candidates(idx);
        self.inject_live_entity_stage1_matches(idx, &raw_clone);
        self.sessions[idx].composing.tab_completion =
            extract_tab_only_completion(&mut self.sessions[idx].composing.all_candidates);
        self.apply_emoji_suggestions(idx);

        Some(self.build_snapshot(idx, true, String::new()))
    }

    /// Runs a single batched neural check over `{的, 地, 得}` grammatical particle swaps of the
    /// Top-1 candidate, promoting a swapped variant only when it beats the original by a strict
    /// hysteresis margin (`+0.12` scaled nats, preventing false flips).
    fn polish_top_candidate_de_particles(
        left_context: &str,
        app_bundle_id: &str,
        reranker: &dyn NeuralReranker,
        cands: &mut Vec<Candidate>,
    ) {
        const DE_PARTICLES: [char; 3] = ['的', '地', '得'];
        const HYSTERESIS_MARGIN: f32 = 0.12;
        const MAX_VARIANTS: usize = 5;

        let Some(top0) = cands.first() else {
            return;
        };
        if matches!(top0.kind, MatchKind::CodeSwitch | MatchKind::Completion) {
            return;
        }
        let orig_text = top0.text.clone();
        let chars: Vec<char> = orig_text.chars().collect();
        let mut variants: Vec<Candidate> = Vec::with_capacity(MAX_VARIANTS + 1);
        variants.push(top0.clone());

        'outer: for (pos, &ch) in chars.iter().enumerate() {
            if !DE_PARTICLES.contains(&ch) {
                continue;
            }
            for &alt in &DE_PARTICLES {
                if alt == ch {
                    continue;
                }
                let mut mutated = chars.clone();
                mutated[pos] = alt;
                let text: String = mutated.into_iter().collect();
                if variants.iter().all(|v| v.text != text) {
                    let mut cand = top0.clone();
                    cand.text = text;
                    variants.push(cand);
                    if variants.len() > MAX_VARIANTS {
                        break 'outer;
                    }
                }
            }
        }
        if variants.len() <= 1 {
            return;
        }

        let scores = reranker.score_batch(left_context, app_bundle_id, &variants);
        let Some(&base_score) = scores.first() else {
            return;
        };
        if !base_score.is_finite() {
            return;
        }
        let mut best_idx = 0usize;
        let mut best_score = base_score;
        for (i, &sc) in scores.iter().enumerate().skip(1) {
            if sc.is_finite() && sc > best_score {
                best_score = sc;
                best_idx = i;
            }
        }
        if best_idx > 0 && (best_score - base_score) >= HYSTERESIS_MARGIN {
            let mut winner = variants[best_idx].clone();
            let winner_text = winner.text.clone();
            // Place the winning variant at Top-1 WITHOUT overwriting/erasing the original Top-1
            // (so e.g. promoting `得` for `de` keeps `的` immediately accessible at Top-2!).
            winner.score = cands[0].score + (best_score - base_score);
            cands.retain(|c| c.text != winner_text);
            cands.insert(0, winner);
        }
    }

    /// Returns a 26-bit lowercase ASCII bitmask (`bit 0 = 'a' .. bit 25 = 'z'`) of keys that can
    /// validly continue the active session's trailing syllable (`DES-370 §1.1`).
    #[must_use]
    pub fn valid_next_pinyin_keys(&self, session_id: u64) -> u32 {
        let sid = SessionId(session_id);
        let Some(sess) = self.sessions.iter().find(|s| s.id == sid) else {
            return 0;
        };
        if sess.composing.keys.is_empty() {
            return 0;
        }
        chime_decoder::valid_next_pinyin_keys(sess.composing.keys.as_str(), self.config.scheme)
    }

    /// Processes a single key event synchronously on the hot path.
    pub fn process_key(
        &mut self,
        session_id: u64,
        event: KeyEvent,
        now_epoch_secs: u64,
    ) -> EngineResponse {
        self.process_key_with_touch_hint(session_id, event, TouchKeyHint::default(), now_epoch_secs)
    }

    /// Processes a single key event accompanied by a 2D touchscreen neighbor hint (`DES-359 §4.2`).
    #[allow(clippy::too_many_lines)]
    pub fn process_key_with_touch_hint(
        &mut self,
        session_id: u64,
        event: KeyEvent,
        touch_hint: TouchKeyHint,
        now_epoch_secs: u64,
    ) -> EngineResponse {
        // Opportunistically drain any finished Stage-2 rerank before handling the new key!
        let _ = self.poll_async_rerank(session_id);

        if event.secure_input || event.has_command_or_ctrl {
            self.reset_session(session_id);
            return EngineResponse::default();
        }

        let Some(idx) = self.touch_session(session_id) else {
            return EngineResponse::default();
        };

        self.sessions[idx].inline_english_mode = self.inline_english_mode;
        if self.inline_english_mode {
            return self.handle_inline_english_key(idx, event, now_epoch_secs);
        }

        let ch = event.ascii_char;
        let is_composing = self.sessions[idx].is_composing();

        // Handle Copilot-style `一路 Tab` contextual ghost completion when idle (even if a comma
        // or space was typed right after the trigger clause, e.g. `月有悲欢离合，` -> `Tab` ->
        // `人有旦夕祸福`)!
        if !is_composing {
            match event.virtual_key() {
                VirtualKey::Tab if !event.shift && !self.sessions[idx].ghost.dismissed => {
                    let resolved_ghost = self.sessions[idx]
                        .ghost
                        .suggestion
                        .take()
                        .or_else(|| self.compute_ghost_for_session(idx));
                    if let Some(ghost) = resolved_ghost {
                        let prev_w = self.sessions[idx].last_committed_word.clone();
                        if !prev_w.is_empty() {
                            self.user_store
                                .record_bigram(&prev_w, &ghost, now_epoch_secs);
                        }
                        self.sessions[idx].last_committed_word.clone_from(&ghost);
                        self.sessions[idx].record_emitted_text(&ghost);
                        self.sessions[idx].ghost.suggestion = self.compute_ghost_for_session(idx);
                        self.maybe_dispatch_neural_ghost(idx);
                        return self.build_snapshot(idx, true, ghost);
                    }
                    self.sessions[idx].context.clear_left();
                    self.sessions[idx].ghost.clear();
                }
                VirtualKey::Escape if self.sessions[idx].ghost.suggestion.is_some() => {
                    // Dismiss ghost suggestion on Escape without passing Esc to host app!
                    self.sessions[idx].ghost.dismiss();
                    return self.build_snapshot(idx, true, String::new());
                }
                VirtualKey::Delete => {
                    // Idle Backspace: keep sliding `left_context` accurate in terminals AND
                    // symmetrically revert any just-auto-committed Top-1 phrase across
                    // `user_habits`, `custom_words`, and `app_affinity`!
                    self.sessions[idx].pop_left_context_chars(1);
                    if let Some(prev) = self.sessions[idx].last_auto_committed.take() {
                        self.user_store.revert_commit_for_app(
                            &prev.reading,
                            &prev.surface,
                            &prev.app_bundle_id,
                        );
                    }
                    self.sessions[idx].ghost.suggestion = None;
                    return EngineResponse {
                        handled: false,
                        chinese_punctuation: self.config.chinese_punctuation,
                        candidate_layout: self.config.candidate_layout,
                        ..EngineResponse::default()
                    };
                }
                VirtualKey::Return => {
                    self.sessions[idx].record_emitted_text("\n");
                    let rolling_app = self.sessions[idx].app_bundle_id.clone();
                    self.record_app_rolling_context(&rolling_app, "\n");
                    self.sessions[idx].last_auto_committed = None;
                    self.sessions[idx].ghost.suggestion = None;
                }
                VirtualKey::Left
                | VirtualKey::Right
                | VirtualKey::Up
                | VirtualKey::Down
                | VirtualKey::PageUp
                | VirtualKey::PageDown
                | VirtualKey::Other(0x73 | 0x77) => {
                    // Cursor moved to an unknown document offset; clear cached `left_context` so
                    // stale trailing CJK never injects a stray Pangu space after
                    // English/whitespace.
                    self.sessions[idx].context.clear_left();
                    self.sessions[idx].ghost.clear();
                }
                _ => {
                    self.sessions[idx].ghost.clear();
                }
            }
        }

        if is_composing
            && let Some(nav_resp) = self.handle_composing_control_key(idx, event, now_epoch_secs)
        {
            return nav_resp;
        }

        // Microsoft Shuangpin uses `;` as the `ing` final key when already composing or after an
        // initial!
        let is_ms_ing_semicolon = self.config.scheme == ShuangpinScheme::Microsoft
            && ch == b';'
            && !self.sessions[idx].composing.keys.is_empty();

        let starts_composing = ch.is_ascii_alphabetic();
        let continues_composing = !self.sessions[idx].composing.keys.is_empty()
            && (ch.is_ascii_alphanumeric()
                || is_ms_ing_semicolon
                || matches!(ch, b'\'' | b'_' | b'.' | b'-' | b'/'));

        if starts_composing || continues_composing {
            self.sessions[idx].composing.push_key(ch, touch_hint);
            return self.recompute_session(idx, now_epoch_secs);
        }

        // Punctuation auto-commits the active candidate while composing in both full-width
        // Chinese and half-width ASCII punctuation modes.
        if is_composing && ch != 0 && PunctuationState::triggers_preedit_commit(ch) {
            return self.commit_preedit_with_punctuation(idx, ch, now_epoch_secs);
        }

        // Smart Chinese full-width punctuation when idle.
        if self.config.chinese_punctuation && ch != 0 && !is_composing {
            let prev_ch = self.sessions[idx].context.last_char();
            if let Some(mapped) = self.sessions[idx].punctuation.map_punctuation(ch, prev_ch) {
                self.sessions[idx].record_emitted_text(mapped);
                let next_ghost = self.compute_ghost_for_session(idx);
                self.sessions[idx].ghost.suggestion.clone_from(&next_ghost);
                return EngineResponse {
                    handled: true,
                    committed_text: mapped.to_string(),
                    chinese_punctuation: self.config.chinese_punctuation,
                    ghost_text: next_ghost.unwrap_or_default(),
                    candidate_layout: self.config.candidate_layout,
                    ..EngineResponse::default()
                };
            }
        }

        // Symmetric Pangu auto-spacing before standalone ASCII digits typed right after CJK Hanzi
        // (`我有` + `100` + `个` -> `我有 100 个` when `pangu_spacing == true`, `我有100个` when
        // false).
        if !is_composing
            && self.config.pangu_spacing
            && ch.is_ascii_digit()
            && self.sessions[idx]
                .context
                .last_char()
                .is_some_and(is_cjk_hanzi)
        {
            let spaced = format!(" {}", char::from(ch));
            self.sessions[idx].record_emitted_text(&spaced);
            return EngineResponse {
                handled: true,
                committed_text: spaced,
                chinese_punctuation: self.config.chinese_punctuation,
                candidate_layout: self.config.candidate_layout,
                candidate_font_size: self.config.candidate_font_size,
                show_status_toast: self.config.show_status_toast,
                ..EngineResponse::default()
            };
        }

        if !is_composing && (ch.is_ascii_graphic() || ch == b' ') {
            let s = char::from(ch).to_string();
            self.sessions[idx].record_emitted_text(&s);
        }

        EngineResponse {
            chinese_punctuation: self.config.chinese_punctuation,
            candidate_layout: self.config.candidate_layout,
            candidate_font_size: self.config.candidate_font_size,
            show_status_toast: self.config.show_status_toast,
            ..EngineResponse::default()
        }
    }

    /// Selects candidate `page_relative_index` (`0..eff_page_size`) on the active page (e.g. mouse
    /// click).
    pub fn select_candidate(
        &mut self,
        session_id: u64,
        page_relative_index: usize,
        now_epoch_secs: u64,
    ) -> EngineResponse {
        let Some(idx) = self.touch_session(session_id) else {
            return EngineResponse::default();
        };
        if !self.sessions[idx].is_composing()
            && let Some(ghost) = self.sessions[idx].ghost.suggestion.take()
        {
            self.sessions[idx].record_emitted_text(&ghost);
            self.sessions[idx].ghost.suggestion = self.compute_ghost_for_session(idx);
            self.maybe_dispatch_neural_ghost(idx);
            return self.build_snapshot(idx, true, ghost);
        }
        let page_size = self.effective_page_size(idx);
        let page_start = (self.sessions[idx].composing.selected_global_idx / page_size) * page_size;
        let global_idx = page_start + page_relative_index;
        self.commit_candidate_global(idx, global_idx, now_epoch_secs, false)
    }

    /// Selects a candidate directly by its 0-based `global_index` across the entire candidate list
    /// (independent of desktop page offsets, for continuous touch-scrolling UIs on iOS).
    pub fn select_candidate_global(
        &mut self,
        session_id: u64,
        global_index: usize,
        now_epoch_secs: u64,
    ) -> EngineResponse {
        let Some(idx) = self.touch_session(session_id) else {
            return EngineResponse::default();
        };
        if !self.sessions[idx].is_composing()
            && let Some(ghost) = self.sessions[idx].ghost.suggestion.take()
        {
            self.sessions[idx].record_emitted_text(&ghost);
            self.sessions[idx].ghost.suggestion = self.compute_ghost_for_session(idx);
            self.maybe_dispatch_neural_ghost(idx);
            return self.build_snapshot(idx, true, ghost);
        }
        self.commit_candidate_global(idx, global_index, now_epoch_secs, false)
    }

    /// Returns a lazy slice `offset..offset+limit` from the session's active ranked candidate list
    /// without mutating pagination state (for iOS continuous horizontal/vertical scrolling).
    #[must_use]
    pub fn candidates_slice(
        &self,
        session_id: u64,
        offset: usize,
        limit: usize,
    ) -> CandidateSliceResponse {
        let sid = SessionId(session_id);
        let Some(sess) = self.sessions.iter().find(|s| s.id == sid) else {
            return CandidateSliceResponse::default();
        };
        let total = sess.composing.all_candidates.len();
        if offset >= total || limit == 0 {
            return CandidateSliceResponse {
                offset: offset.min(total),
                total_candidates: total,
                candidates: Vec::new(),
                candidate_tones: Vec::new(),
            };
        }
        let end = offset.saturating_add(limit).min(total);
        let slice = sess.composing.all_candidates[offset..end].to_vec();
        let first_syl = Self::first_syllable_hint(sess.composing.keys.as_str(), self.config.scheme);
        let tones = Self::compute_candidate_tones(&slice, &first_syl);
        CandidateSliceResponse {
            offset,
            total_candidates: total,
            candidates: slice,
            candidate_tones: tones,
        }
    }

    /// Demotes or purges the learned personal-dictionary entry corresponding to `global_index` in
    /// the active composing session (long-press delete/demote on mobile) and recomputes candidates.
    pub fn demote_candidate_global(
        &mut self,
        session_id: u64,
        global_index: usize,
        now_epoch_secs: u64,
    ) -> EngineResponse {
        let Some(idx) = self.touch_session(session_id) else {
            return EngineResponse::default();
        };
        let Some(chosen) = self.sessions[idx]
            .composing
            .all_candidates
            .get(global_index)
            .cloned()
        else {
            return self.build_snapshot(idx, false, String::new());
        };
        let raw_buf = self.sessions[idx].composing.keys.as_str().to_string();
        let consumed = chosen.consumed_bytes.min(raw_buf.len());
        let reading_slice = if consumed > 0 && raw_buf.is_char_boundary(consumed) {
            &raw_buf[..consumed]
        } else {
            raw_buf.as_str()
        };
        let normalized_reading: String = reading_slice
            .chars()
            .filter(char::is_ascii_alphabetic)
            .map(|c| c.to_ascii_lowercase())
            .collect();
        let replacement_hint = self.sessions[idx]
            .composing
            .all_candidates
            .iter()
            .enumerate()
            .find(|(i, c)| {
                *i != global_index
                    && c.text != chosen.text
                    && !matches!(c.kind, MatchKind::Completion | MatchKind::Emoji)
            })
            .map(|(_, c)| c.text.clone());

        if !normalized_reading.is_empty() && !chosen.text.is_empty() {
            self.user_store
                .demote_or_purge_misrecognition(&normalized_reading, &chosen.text);
            if let Some(alt) = replacement_hint {
                self.user_store
                    .record_negative_feedback(&normalized_reading, &chosen.text, &alt);
            }
            self.sessions[idx].composing.decode_cache.clear();
        }
        let mut resp = self.recompute_session(idx, now_epoch_secs);
        resp.toast_override = format!("已降低「{}」权重", chosen.text);
        resp
    }

    /// Replaces the active session's raw composing buffer (used for interactive syllable splitting
    /// with `'` or truncating back to an earlier syllable on mobile) and recomputes candidates.
    pub fn edit_preedit_raw(
        &mut self,
        session_id: u64,
        new_raw: &str,
        now_epoch_secs: u64,
    ) -> EngineResponse {
        let Some(idx) = self.touch_session(session_id) else {
            return EngineResponse::default();
        };
        let cleaned: String = new_raw
            .chars()
            .filter(|c| c.is_ascii_alphanumeric() || *c == '\'')
            .collect();
        self.sessions[idx].composing.initial_rejected_top1 = None;
        self.sessions[idx]
            .composing
            .keys
            .replace_without_hints(&cleaned);
        self.sessions[idx].composing.decode_cache.clear();
        self.recompute_session(idx, now_epoch_secs)
    }

    fn first_syllable_hint(raw_buffer: &str, scheme: ShuangpinScheme) -> String {
        if raw_buffer.is_empty() {
            return String::new();
        }
        let seg = format_segmented_preedit(raw_buffer, scheme);
        seg.split([' ', '\''])
            .next()
            .unwrap_or_default()
            .to_ascii_lowercase()
    }

    fn compute_candidate_tones(candidates: &[Candidate], first_syllable: &str) -> Vec<u8> {
        candidates
            .iter()
            .map(|c| {
                c.text
                    .chars()
                    .next()
                    .map_or(0, |ch| char_tone_mask_for_syllable(ch, first_syllable))
            })
            .collect()
    }

    /// One-shot stateless decode helper used by CLI and offline benchmark harnesses.
    #[must_use]
    pub fn decode_stateless(
        &self,
        raw_input: &str,
        left_context: &str,
        app_bundle_id: &str,
    ) -> Vec<Candidate> {
        let ctx = DecodeContext {
            left_context,
            app_bundle_id,
            scheme: self.config.scheme,
            fuzzy: self.config.fuzzy,
            pangu_spacing: self.config.pangu_spacing,
            uppercase_triggers_english: self.config.uppercase_triggers_english,
            english_auto_correct: self.config.english_auto_correct,
            now_epoch_secs: 0,
            touch_hints: &[],
            single_initial: self.config.single_letter_shortcuts,
        };
        self.decoder
            .decode(raw_input, &self.lexicon, &self.user_store, &ctx)
    }

    #[allow(clippy::too_many_lines)]
    fn handle_composing_control_key(
        &mut self,
        idx: usize,
        event: KeyEvent,
        now_epoch_secs: u64,
    ) -> Option<EngineResponse> {
        let ch = event.ascii_char;
        let total = self.sessions[idx].composing.all_candidates.len();
        let page_size = self.effective_page_size(idx);
        let grid = self.sessions[idx].composing.grid_expanded;

        match event.virtual_key() {
            VirtualKey::Space => {
                let sel = self.sessions[idx].composing.selected_global_idx;
                return Some(self.commit_candidate_global(idx, sel, now_epoch_secs, true));
            }
            VirtualKey::Return => {
                let mut raw_out = std::mem::take(&mut self.sessions[idx].composing.partial_prefix);
                raw_out.push_str(&self.sessions[idx].composing.keys.take_raw());
                self.sessions[idx].clear_composing();
                let out = apply_boundary_pangu_spacing(
                    self.sessions[idx].context.left(),
                    &raw_out,
                    self.config.pangu_spacing,
                );
                self.sessions[idx].record_emitted_text(&out);
                return Some(EngineResponse {
                    handled: true,
                    committed_text: out,
                    chinese_punctuation: self.config.chinese_punctuation,
                    candidate_layout: self.config.candidate_layout,
                    ..EngineResponse::default()
                });
            }
            VirtualKey::Delete => {
                self.sessions[idx].composing.backspace();
                return Some(self.recompute_session(idx, now_epoch_secs));
            }
            VirtualKey::Escape => {
                if grid {
                    self.sessions[idx].composing.grid_expanded = false;
                    return Some(self.build_snapshot(idx, true, String::new()));
                }
                self.sessions[idx].clear_composing();
                return Some(EngineResponse {
                    handled: true,
                    chinese_punctuation: self.config.chinese_punctuation,
                    candidate_layout: self.config.candidate_layout,
                    ..EngineResponse::default()
                });
            }
            VirtualKey::Tab if total >= 1 => {
                if !event.shift {
                    if let Some(comp) = self.sessions[idx].composing.tab_completion.take() {
                        return Some(self.commit_candidate_value(idx, &comp, 0, now_epoch_secs));
                    }
                    let cur = self.sessions[idx]
                        .composing
                        .selected_global_idx
                        .min(total - 1);
                    let cur_text = &self.sessions[idx].composing.all_candidates[cur].text;
                    if self.lexicon.next_clause_completion(cur_text).is_some()
                        || self.user_store.predict_next_phrase(cur_text).is_some()
                    {
                        return Some(self.commit_candidate_global(idx, cur, now_epoch_secs, false));
                    }
                }
                if total > 1 {
                    let comp = &mut self.sessions[idx].composing;
                    let cur = comp.selected_global_idx;
                    if let Some(prev) = comp.typo_rollback_prev_idx.take() {
                        comp.selected_global_idx = prev.min(total - 1);
                    } else if comp.all_candidates[cur].kind == MatchKind::TypoCorrected {
                        if let Some(exact_idx) = comp.all_candidates.iter().position(|c| {
                            matches!(c.kind, MatchKind::Exact | MatchKind::CodeSwitch)
                        }) {
                            comp.typo_rollback_prev_idx = Some(cur);
                            comp.selected_global_idx = exact_idx;
                        } else {
                            comp.selected_global_idx = (cur + 1) % total;
                        }
                    } else {
                        comp.selected_global_idx = (cur + 1) % total;
                    }
                    comp.user_touched_candidates = true;
                    return Some(self.build_snapshot(idx, true, String::new()));
                }
            }
            VirtualKey::Down if total > 0 => {
                let comp = &mut self.sessions[idx].composing;
                comp.user_touched_candidates = true;
                if !grid && total > page_size {
                    comp.grid_expanded = true;
                } else if grid {
                    let next = comp.selected_global_idx + 5;
                    comp.selected_global_idx = if next < total { next } else { total - 1 };
                } else {
                    comp.selected_global_idx = (comp.selected_global_idx + 1) % total;
                }
                return Some(self.build_snapshot(idx, true, String::new()));
            }
            VirtualKey::Up if total > 0 => {
                let comp = &mut self.sessions[idx].composing;
                comp.user_touched_candidates = true;
                let cur = comp.selected_global_idx;
                if grid {
                    if cur < 5 {
                        comp.grid_expanded = false;
                    } else {
                        comp.selected_global_idx = cur - 5;
                    }
                } else {
                    comp.selected_global_idx = if cur == 0 { total - 1 } else { cur - 1 };
                }
                return Some(self.build_snapshot(idx, true, String::new()));
            }
            VirtualKey::Right if total > 0 => {
                let comp = &mut self.sessions[idx].composing;
                comp.user_touched_candidates = true;
                comp.selected_global_idx = (comp.selected_global_idx + 1) % total;
                return Some(self.build_snapshot(idx, true, String::new()));
            }
            VirtualKey::Left if total > 0 => {
                let comp = &mut self.sessions[idx].composing;
                comp.user_touched_candidates = true;
                let cur = comp.selected_global_idx;
                comp.selected_global_idx = if cur == 0 { total - 1 } else { cur - 1 };
                return Some(self.build_snapshot(idx, true, String::new()));
            }
            VirtualKey::PageDown if total > page_size => {
                let comp = &mut self.sessions[idx].composing;
                comp.user_touched_candidates = true;
                if !grid && self.config.candidate_layout == CandidateLayout::Horizontal {
                    comp.grid_expanded = true;
                }
                let next_page = ((comp.selected_global_idx / page_size) + 1) * page_size;
                comp.selected_global_idx = if next_page < total { next_page } else { 0 };
                return Some(self.build_snapshot(idx, true, String::new()));
            }
            VirtualKey::PageUp if total > page_size => {
                let comp = &mut self.sessions[idx].composing;
                comp.user_touched_candidates = true;
                if !grid && self.config.candidate_layout == CandidateLayout::Horizontal {
                    comp.grid_expanded = true;
                }
                let cur_page = comp.selected_global_idx / page_size;
                comp.selected_global_idx = cur_page.saturating_sub(1) * page_size;
                return Some(self.build_snapshot(idx, true, String::new()));
            }
            _ => {}
        }

        // Configurable candidate page-turning shortcuts (`-`/`=`, `[`/`]`, `,`/`.`).
        let is_next_page_key = (self.config.minus_equal_paging && ch == b'=')
            || (self.config.bracket_paging && ch == b']')
            || (self.config.comma_period_paging && ch == b'.');
        let is_prev_page_key = (self.config.minus_equal_paging && ch == b'-')
            || (self.config.bracket_paging && ch == b'[')
            || (self.config.comma_period_paging && ch == b',');
        if is_next_page_key && total > page_size {
            let comp = &mut self.sessions[idx].composing;
            comp.user_touched_candidates = true;
            if !grid && self.config.candidate_layout == CandidateLayout::Horizontal {
                comp.grid_expanded = true;
            }
            let next_page = ((comp.selected_global_idx / page_size) + 1) * page_size;
            comp.selected_global_idx = if next_page < total { next_page } else { 0 };
            return Some(self.build_snapshot(idx, true, String::new()));
        }
        if is_prev_page_key && total > page_size {
            let comp = &mut self.sessions[idx].composing;
            comp.user_touched_candidates = true;
            if !grid && self.config.candidate_layout == CandidateLayout::Horizontal {
                comp.grid_expanded = true;
            }
            let cur_page = comp.selected_global_idx / page_size;
            comp.selected_global_idx = cur_page.saturating_sub(1) * page_size;
            return Some(self.build_snapshot(idx, true, String::new()));
        }

        // Optional `;` / `'` quick selection of 2nd and 3rd candidates (Sogou/Doubao/Rime style).
        if self.config.semicolon_apostrophe_select && !grid {
            let page_start =
                (self.sessions[idx].composing.selected_global_idx / page_size) * page_size;
            if ch == b';'
                && self.config.scheme != ShuangpinScheme::Microsoft
                && page_size >= 2
                && page_start + 1 < total
            {
                return Some(self.commit_candidate_global(
                    idx,
                    page_start + 1,
                    now_epoch_secs,
                    false,
                ));
            }
            if ch == b'\'' && page_size >= 3 && page_start + 2 < total {
                return Some(self.commit_candidate_global(
                    idx,
                    page_start + 2,
                    now_epoch_secs,
                    false,
                ));
            }
        }

        // Digit selection:
        // - In 5x5 grid: `1..=5` selects column `0..5` on the currently highlighted row!
        // - In compact bar: `1..=bar_size` selects on the current bar page!
        if (b'1'..=b'9').contains(&ch) {
            let rel = usize::from(ch - b'1');
            if grid {
                if rel < 5 {
                    let row_start = (self.sessions[idx].composing.selected_global_idx / 5) * 5;
                    let global_idx = row_start + rel;
                    if global_idx < total {
                        return Some(self.commit_candidate_global(
                            idx,
                            global_idx,
                            now_epoch_secs,
                            false,
                        ));
                    }
                }
            } else if rel < page_size {
                let page_start =
                    (self.sessions[idx].composing.selected_global_idx / page_size) * page_size;
                let global_idx = page_start + rel;
                if global_idx < total {
                    return Some(self.commit_candidate_global(
                        idx,
                        global_idx,
                        now_epoch_secs,
                        false,
                    ));
                }
            }
        }

        // Period `.` when composing a pure Chinese phrase commits active candidate + `。` (or `.`
        // in half-width punctuation mode)!
        let selected_idx = self.sessions[idx].composing.selected_global_idx;
        if ch == b'.'
            && !self.sessions[idx]
                .composing
                .keys
                .as_str()
                .bytes()
                .any(|b| b.is_ascii_digit())
            && self.sessions[idx]
                .composing
                .all_candidates
                .get(selected_idx)
                .is_some_and(|c| c.kind != MatchKind::CodeSwitch)
        {
            return Some(self.commit_preedit_with_punctuation(idx, b'.', now_epoch_secs));
        }

        None
    }

    /// Commits the active composing candidate (flushing any remaining partial tail), appends
    /// either the mapped Chinese full-width punctuation or the literal ASCII punctuation byte,
    /// and refreshes ghost state.
    fn commit_preedit_with_punctuation(
        &mut self,
        idx: usize,
        ch: u8,
        now_epoch_secs: u64,
    ) -> EngineResponse {
        let pick = self.sessions[idx].composing.selected_global_idx;
        let mut resp = self.commit_candidate_global(idx, pick, now_epoch_secs, true);
        // If partial commit left remaining chars, flush top-1 of remainder too.
        if !self.sessions[idx].composing.keys.is_empty() {
            let tail = self.commit_candidate_global(idx, 0, now_epoch_secs, false);
            resp.committed_text.push_str(&tail.committed_text);
        }
        let mut ascii_buf = [0u8; 4];
        let punct: Option<&str> = if self.config.chinese_punctuation {
            let prev_ch = self.sessions[idx].context.last_char();
            self.sessions[idx].punctuation.map_punctuation(ch, prev_ch)
        } else {
            Some(char::from(ch).encode_utf8(&mut ascii_buf))
        };
        if let Some(mapped) = punct {
            resp.committed_text.push_str(mapped);
            self.sessions[idx].record_emitted_text(mapped);
            self.sessions[idx].ghost.suggestion = self.compute_ghost_for_session(idx);
            resp.ghost_text = self.sessions[idx].ghost.text_or_empty();
        }
        resp.preedit_text.clear();
        resp.candidates.clear();
        resp
    }

    #[cfg(feature = "neural-mlx")]
    #[allow(
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss
    )]
    fn record_recompute_burst(&mut self, idx: usize, raw_clone: &str) -> (u64, bool) {
        let now_inst = Instant::now();
        let raw_len = raw_clone.len();
        let ar = &mut self.sessions[idx].composing.async_rerank;
        let gap_ms = ar
            .last_recompute_at
            .map(|prev| now_inst.saturating_duration_since(prev).as_millis() as f32);
        ar.last_recompute_at = Some(now_inst);

        if let Some(g) = gap_ms {
            if g < 360.0 {
                let ema = &mut ar.ema_key_gap_ms;
                *ema = if *ema <= 0.0 {
                    g
                } else {
                    0.65 * *ema + 0.35 * g
                };
            } else if g >= 600.0 {
                ar.ema_key_gap_ms = 0.0;
            }
        }

        let burst_coalesce_ms = if gap_ms.is_some_and(|g| g < 320.0) && raw_len >= 3 {
            let adaptive = (ar.ema_key_gap_ms * 1.30).round() as u64;
            adaptive.clamp(95, 215)
        } else {
            0
        };

        if raw_len < ar.last_route_a_checkpoint_len {
            ar.last_route_a_checkpoint_len = 0;
        }
        let lower_raw = raw_clone.to_ascii_lowercase();
        let need_cp = burst_coalesce_ms > 0
            && raw_len.saturating_sub(ar.last_route_a_checkpoint_len) >= 22
            && (chime_phonetics::can_segment_exact(&lower_raw)
                || !has_incomplete_syllable_tail(&lower_raw));
        if need_cp {
            ar.last_route_a_checkpoint_len = raw_len;
        }
        (burst_coalesce_ms, need_cp)
    }

    fn effective_left_context(&self, idx: usize) -> String {
        const MAX_CTX_CHARS: usize = 128;
        let app_id = &self.sessions[idx].app_bundle_id;
        let direct_left = self.sessions[idx].context.left();
        let direct_chars = direct_left.chars().count();
        let mut effective_left = String::new();
        // Always supplement short AX line context with recent per-app rolling commits (not only
        // when AX returns empty, `clade:RFC-64` M2.6), deduplicating any trailing overlap and
        // preserving `\n` turn boundaries within the 128-char window.
        if direct_chars < MAX_CTX_CHARS
            && let Some(rolling) = self.entity_bus.active_app_rolling_context(app_id)
        {
            if direct_left.trim().is_empty() || rolling.ends_with(direct_left) {
                let char_cnt = rolling.chars().count();
                if char_cnt > MAX_CTX_CHARS {
                    effective_left.extend(rolling.chars().skip(char_cnt - MAX_CTX_CHARS));
                } else {
                    effective_left.push_str(rolling);
                }
            } else {
                let budget = MAX_CTX_CHARS.saturating_sub(direct_chars + 1);
                if budget > 0 {
                    let r_chars = rolling.chars().count();
                    let prefix: String = if r_chars > budget {
                        rolling.chars().skip(r_chars - budget).collect()
                    } else {
                        rolling.to_string()
                    };
                    effective_left.push_str(&prefix);
                    if !prefix.ends_with('\n') && !direct_left.starts_with('\n') {
                        effective_left.push('\n');
                    }
                }
                effective_left.push_str(direct_left);
            }
        } else {
            effective_left.push_str(direct_left);
        }
        effective_left.push_str(&self.sessions[idx].composing.partial_prefix);
        effective_left
    }

    fn recompute_empty_buffer(&mut self, idx: usize) -> EngineResponse {
        #[cfg(feature = "neural-mlx")]
        if let Some(worker) = &self.async_reranker {
            worker.cancel_in_flight_route_a();
        }
        if !self.sessions[idx].composing.partial_prefix.is_empty() {
            let raw_committed = std::mem::take(&mut self.sessions[idx].composing.partial_prefix);
            self.sessions[idx].clear_composing();
            let committed = apply_boundary_pangu_spacing(
                self.sessions[idx].context.left(),
                &raw_committed,
                self.config.pangu_spacing,
            );
            self.sessions[idx].record_emitted_text(&committed);
            self.sessions[idx].ghost.suggestion = self.compute_ghost_for_session(idx);
            return self.build_snapshot(idx, true, committed);
        }
        self.sessions[idx].composing.all_candidates.clear();
        self.build_snapshot(idx, true, String::new())
    }

    #[allow(clippy::too_many_lines)]
    fn recompute_session(&mut self, idx: usize, now_epoch_secs: u64) -> EngineResponse {
        let gen_id = self.sessions[idx].composing.generation.bump();
        self.sessions[idx].composing.selected_global_idx = 0;
        self.sessions[idx].composing.grid_expanded = false;
        self.sessions[idx].ghost.clear();
        self.sessions[idx].composing.typo_rollback_prev_idx = None;
        #[cfg(feature = "neural-mlx")]
        {
            self.sessions[idx]
                .composing
                .async_rerank
                .pending_route_a_gen = None;
            self.sessions[idx].composing.async_rerank.pending_tier2_gen = None;
        }

        if self.sessions[idx].composing.keys.is_empty() {
            return self.recompute_empty_buffer(idx);
        }

        let raw_clone = self.sessions[idx].composing.keys.as_str().to_string();
        #[cfg(feature = "neural-mlx")]
        let (burst_coalesce_ms, need_cache_checkpoint) =
            self.record_recompute_burst(idx, &raw_clone);
        let app_clone = self.sessions[idx].app_bundle_id.clone();
        let effective_left = self.effective_left_context(idx);

        let touch_hints_clone = self.sessions[idx].composing.keys.hints().to_vec();
        let ctx = DecodeContext {
            left_context: &effective_left,
            app_bundle_id: &app_clone,
            scheme: self.config.scheme,
            fuzzy: self.config.fuzzy,
            pangu_spacing: self.config.pangu_spacing,
            uppercase_triggers_english: self.config.uppercase_triggers_english,
            english_auto_correct: self.config.english_auto_correct,
            now_epoch_secs,
            touch_hints: &touch_hints_clone,
            single_initial: self.config.single_letter_shortcuts,
        };
        #[cfg(feature = "neural-mlx")]
        let mut cands = self.decoder.decode_incremental(
            &raw_clone,
            &self.lexicon,
            &self.user_store,
            &ctx,
            &mut self.sessions[idx].composing.decode_cache,
        );
        #[cfg(not(feature = "neural-mlx"))]
        let cands = self.decoder.decode_incremental(
            &raw_clone,
            &self.lexicon,
            &self.user_store,
            &ctx,
            &mut self.sessions[idx].composing.decode_cache,
        );

        #[cfg(feature = "neural-mlx")]
        if !self.sessions[idx].composing.user_touched_candidates
            && self.sessions[idx].composing.partial_prefix.is_empty()
            && let Some(worker) = &self.async_reranker
        {
            match self.dispatch_route_a(
                worker,
                self.sessions[idx].id.raw(),
                gen_id.raw(),
                &app_clone,
                &effective_left,
                !self.sessions[idx].context.right().trim().is_empty(),
                &raw_clone,
                now_epoch_secs,
                burst_coalesce_ms,
                need_cache_checkpoint,
                &cands,
            ) {
                RouteADispatch::Sync(route_a_cands) => {
                    cands = route_a_cands;
                    if worker.has_tier2() {
                        self.sessions[idx].composing.async_rerank.pending_tier2_gen = Some(gen_id);
                    }
                }
                RouteADispatch::PendingAsync => {
                    self.sessions[idx]
                        .composing
                        .async_rerank
                        .pending_route_a_gen = Some(gen_id);
                    if worker.has_tier2() {
                        self.sessions[idx].composing.async_rerank.pending_tier2_gen = Some(gen_id);
                    }
                }
                RouteADispatch::SkipMidSyllable => {}
                RouteADispatch::NotEligible => {
                    cands = Self::rerank_candidates_with_budget(
                        worker,
                        self.sessions[idx].id.raw(),
                        gen_id.raw(),
                        app_clone,
                        effective_left,
                        &raw_clone,
                        cands,
                        self.tuning.timing,
                    );
                }
            }
        }
        #[cfg(not(feature = "neural-mlx"))]
        let _ = gen_id;

        self.sessions[idx].composing.all_candidates = cands;
        self.normalize_and_dedup_candidates(idx);
        self.inject_live_entity_stage1_matches(idx, &raw_clone);
        // Sacred Bar Exactness Invariant: extract ALL `MatchKind::Completion` candidates out of
        // `all_candidates` into `tab_completion` so Space / `1..9` / mouse selection NEVER commit
        // untyped characters; continuations/completions trigger EXCLUSIVELY via `Tab`.
        self.sessions[idx].composing.tab_completion =
            extract_tab_only_completion(&mut self.sessions[idx].composing.all_candidates);
        self.apply_emoji_suggestions(idx);

        self.build_snapshot(idx, true, String::new())
    }

    fn normalize_and_dedup_candidates(&mut self, idx: usize) {
        Self::normalize_and_dedup_candidates_with(
            self.config.normalize_variants,
            &self.variant_normalizer,
            &mut self.sessions[idx].composing.all_candidates,
        );
    }

    fn normalize_and_dedup_candidates_with(
        enabled: bool,
        normalizer: &VariantNormalizer,
        cands: &mut Vec<Candidate>,
    ) {
        if !enabled || normalizer.is_empty() || cands.is_empty() {
            return;
        }
        let mut seen: Vec<(String, usize)> = Vec::with_capacity(cands.len());
        let mut out: Vec<Candidate> = Vec::with_capacity(cands.len());
        for mut cand in cands.drain(..) {
            if !matches!(cand.kind, MatchKind::CodeSwitch | MatchKind::Emoji)
                && let std::borrow::Cow::Owned(normalized) = normalizer.normalize(&cand.text)
            {
                cand.text = normalized;
            }
            let key = (cand.text.clone(), cand.consumed_bytes);
            if !seen.iter().any(|existing| existing == &key) {
                seen.push(key);
                out.push(cand);
            }
        }
        *cands = out;
    }

    /// Surfaces exact or prefix-matched RAM-only live screen/clipboard entities (`BidirEditTagger`,
    /// `Clade`, `陈晓岚`) directly into Frame-0 Stage-1 candidates so they appear with zero latency
    /// even when absent from the static lexicon.
    fn inject_live_entity_stage1_matches(&mut self, idx: usize, raw_clone: &str) {
        if self.entity_bus.live_is_empty() || raw_clone.len() < 2 {
            return;
        }
        let raw_clean: String = raw_clone
            .bytes()
            .filter(|b| *b != b'\'')
            .map(|b| char::from(b.to_ascii_lowercase()))
            .collect();
        if raw_clean.len() < 2 {
            return;
        }
        let now = Instant::now();
        let top_score = self.sessions[idx]
            .composing
            .all_candidates
            .first()
            .map_or(0.0, |c| c.score);
        let mut exact_hits: Vec<String> = Vec::new();
        let mut prefix_hits: Vec<String> = Vec::new();
        for entry in self.entity_bus.live_entities_rev() {
            if now.saturating_duration_since(entry.last_seen) >= Duration::from_mins(10) {
                continue;
            }
            let surf = &entry.surface;
            let key = &entry.compact_key;
            if key == &raw_clean {
                if !exact_hits.contains(surf) {
                    exact_hits.push(surf.clone());
                }
            } else if entry.is_ascii
                && raw_clean.len() >= 4
                && key.len() > raw_clean.len()
                && key.starts_with(&raw_clean)
                && !chime_phonetics::can_segment_exact(&raw_clean)
                && !prefix_hits.contains(surf)
                && prefix_hits.len() < 2
            {
                prefix_hits.push(surf.clone());
            }
        }
        let cands = &mut self.sessions[idx].composing.all_candidates;
        for surf in exact_hits.into_iter().rev() {
            if let Some(pos) = cands
                .iter()
                .position(|c| c.text == surf && c.consumed_bytes == raw_clone.len())
            {
                let mut item = cands.remove(pos);
                item.score = top_score + 0.50;
                item.kind = MatchKind::Exact;
                cands.insert(0, item);
            } else {
                cands.insert(
                    0,
                    Candidate {
                        text: surf,
                        score: top_score + 0.50,
                        kind: MatchKind::Exact,
                        consumed_bytes: raw_clone.len(),
                    },
                );
            }
        }
        for surf in prefix_hits {
            if !cands.iter().any(|c| c.text == surf) {
                let insert_at = cands.len().min(1);
                cands.insert(
                    insert_at,
                    Candidate {
                        text: surf,
                        score: top_score - 0.15,
                        kind: MatchKind::Completion,
                        consumed_bytes: raw_clone.len(),
                    },
                );
            }
        }
    }

    fn apply_emoji_suggestions(&mut self, idx: usize) {
        let raw = self.sessions[idx].composing.keys.as_str().to_string();
        let is_dev = UserStore::is_developer_app(&self.sessions[idx].app_bundle_id);
        let now_dt_secs = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_secs());
        datetime::inject_date_time_candidates(
            &mut self.sessions[idx].composing.all_candidates,
            &raw,
            now_dt_secs,
            self.config.date_time_shortcuts,
        );
        emoji::inject_emoji_and_kaomoji(
            &mut self.sessions[idx].composing.all_candidates,
            &raw,
            emoji::EmojiSuggestionOptions {
                emoji_enabled: self.config.emoji_suggestions,
                kaomoji_enabled: self.config.kaomoji_suggestions,
                suppress_in_ide: self.config.suppress_emoji_in_ide,
                is_developer_app: is_dev,
            },
        );
    }

    #[allow(clippy::too_many_lines)]
    fn commit_candidate_global(
        &mut self,
        idx: usize,
        global_idx: usize,
        now_epoch_secs: u64,
        allow_route_a_flush: bool,
    ) -> EngineResponse {
        #[cfg(not(feature = "neural-mlx"))]
        let _ = allow_route_a_flush;
        #[cfg(feature = "neural-mlx")]
        if allow_route_a_flush
            && global_idx == 0
            && !self.sessions[idx].composing.user_touched_candidates
            && self.sessions[idx].composing.partial_prefix.is_empty()
            && !self.sessions[idx].composing.keys.is_empty()
        {
            let cur_gen = self.sessions[idx].composing.generation;
            let route_a_pending = self.sessions[idx]
                .composing
                .async_rerank
                .pending_route_a_gen
                == Some(cur_gen);
            if route_a_pending {
                let within_legacy_window = self.sessions[idx]
                    .composing
                    .async_rerank
                    .last_recompute_at
                    .is_some_and(|t| {
                        t.elapsed()
                            <= Duration::from_millis(self.tuning.timing.commit_flush_max_age_ms)
                    });
                if self.tuning.timing.flush_whenever_route_a_pending || within_legacy_window {
                    self.sessions[idx]
                        .composing
                        .async_rerank
                        .pending_route_a_gen = None;
                    self.sessions[idx].composing.async_rerank.pending_tier2_gen = None;
                    let session_id = self.sessions[idx].id.raw();
                    let generation_id = cur_gen.raw();
                    if let Some(ra) = self.async_reranker.as_ref().and_then(|worker| {
                        worker.flush_and_wait_route_a(
                            session_id,
                            generation_id,
                            Duration::from_millis(self.tuning.timing.commit_flush_timeout_ms),
                        )
                    }) && !ra.candidates.is_empty()
                    {
                        self.counters.inc_commit_route_a_flushed();
                        let app_bundle_id = self.sessions[idx].app_bundle_id.clone();
                        let effective_left = self.effective_left_context(idx);
                        let raw_clone = self.sessions[idx].composing.keys.as_str().to_string();
                        let mut displayed = self.sessions[idx].composing.all_candidates.clone();
                        emoji::strip_emoji_candidates(&mut displayed);
                        self.sessions[idx].composing.all_candidates = self
                            .merge_route_a_candidates(
                                &app_bundle_id,
                                &effective_left,
                                &raw_clone,
                                now_epoch_secs,
                                &displayed,
                                ra.candidates,
                            );
                        self.normalize_and_dedup_candidates(idx);
                    } else {
                        self.counters.inc_commit_route_a_timeout();
                    }
                } else {
                    self.counters.inc_commit_stage1_under_80ms();
                }
            } else if self.async_reranker.is_some() {
                self.counters.inc_commit_route_a_ready();
            } else {
                self.counters.inc_commit_stage1_only();
            }
        }

        let Some(chosen) = self.sessions[idx]
            .composing
            .all_candidates
            .get(global_idx)
            .cloned()
        else {
            return EngineResponse::default();
        };
        self.commit_candidate_value(idx, &chosen, global_idx, now_epoch_secs)
    }

    #[allow(clippy::too_many_lines)]
    fn commit_candidate_value(
        &mut self,
        idx: usize,
        chosen: &Candidate,
        global_idx: usize,
        now_epoch_secs: u64,
    ) -> EngineResponse {
        // Step-by-step partial prefix selection (`consumed_bytes < keys.len()`)!
        let buf_len = self.sessions[idx].composing.keys.len();
        let consume = chosen.consumed_bytes.min(buf_len);
        if consume > 0 && consume < buf_len {
            if self.sessions[idx].composing.partial_prefix.is_empty()
                && self.sessions[idx].composing.initial_rejected_top1.is_none()
                && let Some(top0) = self.sessions[idx].composing.all_candidates.first()
                && top0.consumed_bytes == buf_len
                && !matches!(top0.kind, MatchKind::CodeSwitch | MatchKind::Emoji)
                && (2..=6).contains(&top0.text.chars().count())
            {
                self.sessions[idx].composing.initial_rejected_top1 = Some(top0.text.clone());
            }
            let prefix_keys =
                self.sessions[idx].composing.keys.as_str()[..consume].to_ascii_lowercase();
            let app_id = self.sessions[idx].app_bundle_id.clone();
            self.user_store
                .record_commit(&prefix_keys, &chosen.text, &app_id, now_epoch_secs);
            self.sessions[idx]
                .composing
                .accept_partial(consume, &chosen.text);
            return self.recompute_session(idx, now_epoch_secs);
        }

        // Full completion of the sentence!
        #[cfg(feature = "neural-mlx")]
        if let Some(worker) = &self.async_reranker {
            worker.cancel_in_flight_route_a();
        }
        let tail_reading = self.sessions[idx].composing.keys.take_raw();
        let full_keys = std::mem::take(&mut self.sessions[idx].composing.full_sentence_keys);
        let partial_prefix = std::mem::take(&mut self.sessions[idx].composing.partial_prefix);
        let initial_rejected = self.sessions[idx].composing.initial_rejected_top1.take();
        let had_partial_prefix = !partial_prefix.is_empty();

        // Emoji & Kaomoji commits stay 100% clean: never penalize #1 Chinese word, never record
        // SQLite habits/bigrams, and never pollute the neural LM left context!
        if chosen.kind == MatchKind::Emoji {
            let mut output = String::new();
            if !partial_prefix.is_empty() {
                let spaced_prefix = apply_boundary_pangu_spacing(
                    self.sessions[idx].context.left(),
                    &partial_prefix,
                    self.config.pangu_spacing,
                );
                self.sessions[idx].record_emitted_text(&spaced_prefix);
                output.push_str(&spaced_prefix);
            }
            output.push_str(&chosen.text);
            // Clear rolling `left_context` so characters typed before an emoji/kaomoji never
            // leak into subsequent Pangu auto-spacing or decimal/colon punctuation exemptions,
            // while keeping the emoji itself out of neural LM context.
            self.sessions[idx].context.clear_left();
            self.sessions[idx].clear_composing();
            self.sessions[idx].ghost.suggestion = None;
            return self.build_snapshot(idx, true, output);
        }

        let mut final_text = partial_prefix;
        final_text.push_str(&chosen.text);
        let app_id = self.sessions[idx].app_bundle_id.clone();

        let raw_learn_key = if full_keys.is_empty() {
            tail_reading.as_str()
        } else {
            full_keys.as_str()
        };
        let lower_learn_key = raw_learn_key.to_ascii_lowercase();
        let final_char_cnt = final_text.chars().count();
        let is_all_cjk = final_char_cnt > 0
            && final_text
                .chars()
                .all(|c| ('\u{4E00}'..='\u{9FA5}').contains(&c));
        let is_ephemeral_dt =
            datetime::is_ephemeral_date_time_expansion(&tail_reading, &chosen.text);
        // Only classify OOV personal phrases when the result is actually needed (non-#1 / partial
        // composition or Full Pinyin apostrophe folding), keeping regular Top-1 commits zero-cost.
        let needs_oov_check = !is_ephemeral_dt
            && is_all_cjk
            && (2..=6).contains(&final_char_cnt)
            && (had_partial_prefix
                || global_idx > 0
                || (self.config.scheme == ShuangpinScheme::Full && lower_learn_key.contains('\'')));
        let is_oov_personal =
            needs_oov_check && voice_bridge::is_oov_personal_cjk_phrase(&self.lexicon, &final_text);
        let learn_key: String = if is_oov_personal
            && let Some(folded) =
                chime_phonetics::fold_oov_apostrophes(&lower_learn_key, self.config.scheme)
        {
            folded
        } else {
            lower_learn_key
        };
        let top_rejected_pair = if !is_ephemeral_dt && had_partial_prefix {
            if is_all_cjk
                && (2..=6).contains(&final_char_cnt)
                && !final_text
                    .chars()
                    .any(chime_lexicon::is_personal_entity_particle)
                && let Some(rej) = initial_rejected
                && rej != final_text
            {
                Some(rej)
            } else {
                None
            }
        } else if !is_ephemeral_dt
            && global_idx > 0
            && let Some(top_rejected) = self.sessions[idx].composing.all_candidates.first()
            && top_rejected.consumed_bytes == chosen.consumed_bytes
        {
            Some(top_rejected.text.clone())
        } else {
            None
        };
        let auto_commit_override = if !is_ephemeral_dt
            && top_rejected_pair.is_none()
            && let Some(prev) = &self.sessions[idx].last_auto_committed
            && prev.reading == learn_key
            && prev.surface != final_text
        {
            Some(prev.surface.clone())
        } else {
            None
        };
        let high_info_entity = !is_ephemeral_dt
            && (top_rejected_pair.is_some() || auto_commit_override.is_some())
            && voice_bridge::is_high_information_entity(&self.lexicon, &final_text);

        let now_ms = now_epoch_secs.saturating_mul(1000);
        let last_voice_log_id = self.sessions[idx].voice.last_voice_log_id;
        let voice_repair_span = if let Some((voice_text, voice_ts)) =
            self.sessions[idx].voice.last_voice_commit.as_ref()
            && now_epoch_secs.saturating_sub(*voice_ts) <= 60
        {
            find_phonetic_repair_span(voice_text, &final_text)
        } else {
            None
        };
        let voice_repair_wrong_reading = voice_repair_span
            .as_deref()
            .and_then(voice_bridge::derive_entity_reading);
        let prev_word = self.sessions[idx].last_committed_word.clone();
        let left_ctx_snapshot = self.sessions[idx].context.left().to_string();
        let record_training = self.config.record_training_samples;
        let record_timeline = record_training || self.config.voice.debug_mode;

        // Batch all per-commit SQLite WAL writes into a single atomic transaction (`clade:RFC-64`
        // M4.5).
        self.user_store.with_batch_transaction(|store| {
            if !is_ephemeral_dt {
                if let Some(ref rejected) = top_rejected_pair {
                    store.record_negative_feedback(&learn_key, rejected, &final_text);
                } else if let Some(ref prev_word_rej) = auto_commit_override {
                    store.record_negative_feedback(&learn_key, prev_word_rej, &final_text);
                }
                store.record_commit(&learn_key, &final_text, &app_id, now_epoch_secs);
            }

            if let Some(ref wrong_span) = voice_repair_span {
                if let Some(ref wrong_reading) = voice_repair_wrong_reading {
                    store.demote_or_purge_misrecognition(wrong_reading, wrong_span);
                }
                store.record_commit(&learn_key, &final_text, &app_id, now_epoch_secs);
                store.record_commit(&learn_key, &final_text, &app_id, now_epoch_secs);
                store.record_timeline_event(
                    now_ms,
                    "keyboard_repair",
                    &app_id,
                    &final_text,
                    wrong_span,
                    &final_text,
                    last_voice_log_id,
                );
            } else if record_timeline {
                store.record_timeline_event(now_ms, "keyboard", &app_id, &final_text, "", "", 0);
            }

            if !prev_word.is_empty() {
                store.record_bigram(&prev_word, &final_text, now_epoch_secs);
            }

            if record_training {
                store.record_typing_sample(
                    &TypingSample {
                        left_context: left_ctx_snapshot,
                        raw_keys: learn_key.clone(),
                        committed_surface: final_text.clone(),
                        app_bundle_id: app_id.clone(),
                    },
                    now_epoch_secs,
                );
            }
        });

        if high_info_entity || voice_repair_span.is_some() {
            let _ = self.promote_live_entity(&final_text);
        } else if is_oov_personal && (had_partial_prefix || global_idx > 0) {
            let _ = self.promote_live_entity_scoped(&final_text, &app_id, true);
        }

        self.sessions[idx]
            .last_committed_word
            .clone_from(&final_text);
        self.entity_bus.record_recent_entity(&final_text);

        let spaced_output = apply_boundary_pangu_spacing(
            self.sessions[idx].context.left(),
            &final_text,
            self.config.pangu_spacing,
        );
        self.sessions[idx].last_auto_committed = Some(LastAutoCommit {
            reading: learn_key,
            surface: final_text,
            app_bundle_id: app_id.clone(),
        });
        self.sessions[idx].record_emitted_text(&spaced_output);
        self.record_app_rolling_context(&app_id, &spaced_output);
        self.sessions[idx].clear_composing();
        self.sessions[idx].ghost.suggestion = self.compute_ghost_for_session(idx);
        self.maybe_dispatch_neural_ghost(idx);

        self.build_snapshot(idx, true, spaced_output)
    }

    pub(crate) fn record_app_rolling_context(&mut self, app_bundle_id: &str, text: &str) {
        self.entity_bus
            .record_app_rolling_context(app_bundle_id, text);
    }

    pub(crate) fn record_app_discourse_history(&mut self, app_bundle_id: &str, text: &str) {
        self.entity_bus
            .record_app_discourse_history(app_bundle_id, text);
    }

    /// Returns the active per-app block-sliding cross-modal discourse history (`[HISTORY]`) if
    /// fresh within the 20-minute session window.
    #[must_use]
    pub fn active_discourse_history(&self, app_bundle_id: &str) -> Option<&str> {
        self.entity_bus.active_discourse_history(app_bundle_id)
    }

    fn effective_page_size(&self, idx: usize) -> usize {
        if self.sessions[idx].composing.grid_expanded {
            25
        } else {
            self.config.page_size.max(1)
        }
    }

    #[cfg(feature = "neural-mlx")]
    fn active_dynamic_entities(
        &self,
        lower_raw: &str,
        app_bundle_id: &str,
        now_epoch_secs: u64,
    ) -> Vec<(String, String, f32)> {
        let raw_clean: String = lower_raw.chars().filter(|&c| c != '\'').collect();
        if raw_clean.len() < 2 {
            return Vec::new();
        }
        let mut out: Vec<(String, String, f32)> = Vec::new();
        let now = Instant::now();
        // 1. Live screen/window/clipboard & 1-correction entities (highest priority, both ASCII &
        //    CJK, 10-min TTL, RAM-only).
        let ent_cfg = self.tuning.entity;
        for entry in self.entity_bus.live_entities_rev() {
            if now.saturating_duration_since(entry.last_seen) >= Duration::from_mins(10) {
                continue;
            }
            let surf = &entry.surface;
            let key = &entry.compact_key;
            let min_len = if entry.is_ascii { 2 } else { 4 };
            if key.len() >= min_len
                && raw_clean.contains(key.as_str())
                && !out.iter().any(|(_, s, _)| s == surf)
            {
                out.push((key.clone(), surf.clone(), ent_cfg.live_session_boost));
                if out.len() >= 16 {
                    break;
                }
            }
        }
        // 2. Persistent SQLite personal entities (`user_store`).
        if raw_clean.len() >= 4 {
            for item in self
                .user_store
                .matching_personal_entities(&raw_clean, now_epoch_secs, 32)
            {
                if !out.iter().any(|(_, s, _)| s == &item.1) {
                    out.push(item);
                }
            }
        }
        // 3. Recent cross-window committed entities (30-min TTL).
        let overrides: HashMap<&str, &str> = HashMap::new();
        for ent in self.entity_bus.active_recent_entities() {
            if out.iter().any(|(_, s, _)| s == &ent) {
                continue;
            }
            if ent.is_ascii() {
                let compact: String = ent
                    .bytes()
                    .filter(u8::is_ascii_alphabetic)
                    .map(|b| char::from(b.to_ascii_lowercase()))
                    .collect();
                if compact.len() >= 3 && raw_clean.contains(&compact) {
                    out.push((compact, ent, ent_cfg.ascii_entity_boost));
                }
            } else if raw_clean.len() >= 4
                && let Some(py_spaced) = chime_lexicon::annotate_chinese_word(&ent, &overrides)
            {
                let compact: String = py_spaced.chars().filter(|c| !c.is_whitespace()).collect();
                if compact.len() >= 4 && raw_clean.contains(&compact) {
                    out.push((compact, ent, ent_cfg.cjk_entity_boost));
                }
            }
        }
        // 4. Curated Lexicon tech English & modern domain terminology bridge.
        if raw_clean.len() >= 4 {
            let is_dev_app = UserStore::is_developer_app(app_bundle_id);
            for item in self
                .lexicon
                .matching_route_a_domain_hints(&raw_clean, is_dev_app, 10)
            {
                if !out.iter().any(|(_, s, _)| s == &item.1) {
                    out.push(item);
                }
            }
        }
        out
    }

    fn compute_ghost_for_session(&self, idx: usize) -> Option<String> {
        let left = self.sessions[idx].context.left();
        if let Some(couplet_next) = self.lexicon.next_clause_completion(left) {
            return Some(couplet_next);
        }
        self.user_store.predict_next_phrase(left)
    }

    /// Fires a non-blocking, lowest-priority post-commit neural ghost suggestion job (`EAGLE-1L`
    /// and `SmartPunctHead`) on the Metal GPU worker whenever no deterministic couplet/bigram ghost
    /// is already queued.
    #[cfg(not(feature = "neural-mlx"))]
    #[allow(clippy::unused_self)]
    const fn maybe_dispatch_neural_ghost(&mut self, _idx: usize) {}

    /// Fires a non-blocking, lowest-priority post-commit neural ghost suggestion job (`EAGLE-1L`
    /// and `SmartPunctHead`) on the Metal GPU worker whenever no deterministic couplet/bigram ghost
    /// is already queued.
    #[cfg(feature = "neural-mlx")]
    fn maybe_dispatch_neural_ghost(&mut self, idx: usize) {
        let enable_eagle = self.config.neural_ghost_tab;
        let enable_smart_punct = self.config.smart_punct_ghost && self.config.chinese_punctuation;
        if !enable_eagle && !enable_smart_punct {
            return;
        }
        let Some(worker) = self.async_reranker.as_ref() else {
            return;
        };
        if !worker.has_neural_ghost() {
            return;
        }
        let sess = &mut self.sessions[idx];
        if sess.is_composing() || sess.ghost.suggestion.is_some() || sess.inline_english_mode {
            return;
        }
        sess.ghost.dismissed = false;
        let gen_id = sess.composing.generation.bump();
        let _ = worker.try_submit_ghost(chime_neural::GhostJob {
            session_id: sess.id.raw(),
            generation_id: gen_id.raw(),
            left_context: sess.context.left().to_string(),
            enable_eagle,
            enable_smart_punct,
        });
    }

    fn build_snapshot(&self, idx: usize, handled: bool, committed_text: String) -> EngineResponse {
        let sess = &self.sessions[idx];
        let page_size = self.effective_page_size(idx);
        let total = sess.composing.all_candidates.len();
        let total_pages = if total == 0 {
            0
        } else {
            total.div_ceil(page_size)
        };
        let sel = sess
            .composing
            .selected_global_idx
            .min(total.saturating_sub(1));
        let page_index = if total == 0 { 0 } else { sel / page_size };
        let page_start = page_index * page_size;
        let page_end = (page_start + page_size).min(total);
        let page_slice = if total == 0 {
            Vec::new()
        } else {
            sess.composing.all_candidates[page_start..page_end].to_vec()
        };
        let highlighted_index = sel.saturating_sub(page_start);

        let raw_str = sess.composing.keys.as_str();
        let segmented_raw = format_segmented_preedit(raw_str, self.config.scheme);
        let preedit_text = if sess.composing.partial_prefix.is_empty() {
            segmented_raw
        } else if segmented_raw.is_empty() {
            sess.composing.partial_prefix.clone()
        } else {
            format!("{} {}", sess.composing.partial_prefix, segmented_raw)
        };

        let first_syl = Self::first_syllable_hint(raw_str, self.config.scheme);
        let candidate_tones = Self::compute_candidate_tones(&page_slice, &first_syl);

        EngineResponse {
            handled,
            committed_text,
            preedit_text,
            candidates: page_slice,
            highlighted_index,
            page_index,
            total_pages,
            total_candidates: total,
            candidate_tones,
            inline_english_mode: sess.inline_english_mode,
            chinese_punctuation: self.config.chinese_punctuation,
            grid_expanded: sess.composing.grid_expanded,
            ghost_text: sess.ghost.text_or_empty(),
            candidate_layout: self.config.candidate_layout,
            candidate_font_size: self.config.candidate_font_size,
            show_status_toast: self.config.show_status_toast,
            replace_prev_chars: 0,
            toast_override: String::new(),
            generation_id: sess.composing.generation.raw(),
        }
    }

    fn touch_session(&mut self, session_id: u64) -> Option<usize> {
        let sid = SessionId(session_id);
        let pos = self.sessions.iter().position(|s| s.id == sid)?;
        if pos + 1 != self.sessions.len()
            && let Some(sess) = self.sessions.remove(pos)
        {
            self.sessions.push_back(sess);
            return Some(self.sessions.len() - 1);
        }
        Some(pos)
    }
}

pub(crate) fn is_cjk_hanzi(c: char) -> bool {
    ('\u{4E00}'..='\u{9FA5}').contains(&c)
}

/// Returns `true` when `lower_raw` ends with an incomplete `1..=5` letter Pinyin syllable prefix
/// (such as `"zho"`, `"zhon"`, `"jintia"`, `"zhongg"`, `"xua"`, `"qion"`, `"nia"`) immediately
/// following either the start of input or a canonically segmentable prefix.
#[cfg(any(feature = "neural-mlx", test))]
fn has_incomplete_syllable_tail(lower_raw: &str) -> bool {
    let n = lower_raw.len();
    if n == 0 || !lower_raw.bytes().all(|b| b.is_ascii_lowercase()) {
        return false;
    }
    let max_tail = n.min(5);
    for tail_len in 1..=max_tail {
        let split = n - tail_len;
        let tail = &lower_raw[split..];
        if !chime_phonetics::is_proper_syllable_prefix(tail) {
            continue;
        }
        if split == 0 || chime_phonetics::can_segment_exact(&lower_raw[..split]) {
            return true;
        }
    }
    false
}

pub(crate) fn is_terminal_app(app_bundle_id: &str) -> bool {
    let lower = app_bundle_id.to_ascii_lowercase();
    [
        "ghostty",
        "terminal",
        "iterm",
        "warp",
        "alacritty",
        "kitty",
        "wezterm",
        "hyper",
    ]
    .iter()
    .any(|pat| lower.contains(pat))
}

#[cfg(feature = "neural-mlx")]
enum RouteADispatch {
    Sync(Vec<Candidate>),
    PendingAsync,
    SkipMidSyllable,
    NotEligible,
}

#[cfg(feature = "neural-mlx")]
#[derive(Debug)]
struct MidpointPrefixAdapter {
    worker: AsyncRerankHandle,
}

#[cfg(feature = "neural-mlx")]
impl chime_decoder::NeuralReranker for MidpointPrefixAdapter {
    fn supports_final_rerank(&self) -> bool {
        false
    }

    fn score_batch(
        &self,
        _left_context: &str,
        _app_bundle_id: &str,
        candidates: &[Candidate],
    ) -> Vec<f32> {
        vec![0.0; candidates.len()]
    }

    fn score_open_prefix_batch(
        &self,
        left_context: &str,
        app_bundle_id: &str,
        candidates: &[Candidate],
    ) -> Vec<f32> {
        // Never stall Stage-1 on the UI thread when the dedicated Metal GPU worker is already
        // executing a previous Route-A beam search or rerank!
        if self.worker.is_busy() {
            return vec![0.0; candidates.len()];
        }
        let texts: Vec<String> = candidates.iter().map(|c| c.text.clone()).collect();
        self.worker.score_sync_mode_with_timeout(
            left_context,
            app_bundle_id,
            &texts,
            true,
            Some(Duration::from_millis(5)),
        )
    }
}

fn apply_boundary_pangu_spacing(left_context: &str, committed: &str, enabled: bool) -> String {
    if !enabled || left_context.is_empty() || committed.is_empty() {
        return committed.to_string();
    }
    let Some(prev_ch) = left_context.chars().last() else {
        return committed.to_string();
    };
    let Some(first_ch) = committed.chars().next() else {
        return committed.to_string();
    };
    let needs_space = (is_cjk_hanzi(prev_ch) && first_ch.is_ascii_alphanumeric())
        || (prev_ch.is_ascii_alphanumeric() && is_cjk_hanzi(first_ch));
    if needs_space {
        let mut out = String::with_capacity(committed.len() + 1);
        out.push(' ');
        out.push_str(committed);
        out
    } else {
        committed.to_string()
    }
}

/// Removes every `MatchKind::Completion` (untyped future characters) from `cands` and returns the
/// highest-scoring completion (if any) for exclusive `Tab`-key triggering.
fn extract_tab_only_completion(cands: &mut Vec<Candidate>) -> Option<Candidate> {
    let mut best: Option<Candidate> = None;
    let mut i = 0;
    while i < cands.len() {
        if cands[i].kind == MatchKind::Completion {
            let comp = cands.remove(i);
            if best.as_ref().is_none_or(|b| comp.score > b.score) {
                best = Some(comp);
            }
        } else {
            i += 1;
        }
    }
    best
}

#[cfg(test)]
mod tests;
