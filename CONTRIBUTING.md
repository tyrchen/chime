# Contributing to Chime

Thank you for contributing to **Chime**, an offline Apple Silicon neural Chinese Pinyin IME and bilingual voice dictation engine built in Rust, Swift 6, and Metal.

## Architecture & Engineering Principles

1. **Make illegal states unrepresentable**: Prefer strongly typed value objects (`SessionId`, `GenerationId`, `EntityScope`, `KeyStrokeBuffer`, `RollingContext`) and cohesive sub-state structs/enums over flat bags of booleans, parallel containers, or stringly-typed sentinels.
2. **Narrow, explicit boundaries**:
   - Communicate across modules via traits (`StaticLexiconLookup`, `NeuralReranker`) and typed structs rather than reaching into internal storage fields.
   - Keep `crates/ffi` a thin, panic-guarded hourglass waist (`ffi_guard`). Never duplicate or guess Rust business logic inside Swift.
3. **Zero-allocation hot paths**: Stage-1 decoding and Route-A candidate merging execute on every keystroke (`< 2 ms` budget). Avoid per-keystroke heap allocations, regexes, or unbatched SQLite writes.
4. **No new god functions or god structs**: Do not add new `#[allow(clippy::too_many_lines)]` or `#[allow(clippy::struct_excessive_bools)]` suppressions. Decompose new logic into focused, testable units.

## Non-Negotiable PR Review Standard: Full Lifecycle Closure

Input methods run inside long-lived system daemons (`IMKServer`) across dozens of heterogeneous apps (native AppKit, Electron, Chromium, Qt, terminals). Almost every subtle IME bug stems from an **incomplete state lifecycle**.

Accordingly, **Full Lifecycle Closure** is a non-negotiable merge gate for every PR that introduces, mutates, caches, or persists state:

| # | Lifecycle Dimension | Mandatory Requirement |
| :- | :--- | :--- |
| 1 | **Init & First Event** | Every session, slot, and cache is initialized before its first read or write. Never read state before `ensureSlot` / session creation. |
| 2 | **Forward Transition** | Every state has a single authoritative owner. Cross-layer consumers read explicit signals instead of guessing with heuristics. |
| 3 | **Mid-Flight Edit & Cancel** | Backspace (`Delete`), appending keys after partial selection, `Escape`, `Cmd+*` shortcuts, cursor navigation, `Return`, and `Tab` must explicitly define whether state resets, rolls back, or stays valid. |
| 4 | **All Commit & Special Exits** | Cover regular commit, partial prefix composition, `MatchKind::Emoji`/kaomoji, inline English auto-correct, smart punctuation, voice commits, and mode toggles (`Shift`/`CapsLock`/`Control`). |
| 5 | **Undo & Revert Symmetry** | If a write updates multiple tables or caches (`user_habits`, `custom_words`, `app_affinity`, RAM entity bus), its undo/revert path must roll back all of them symmetrically without leaving ghost entries. |
| 6 | **Reuse, Focus & Scope** | Reused controllers (`IMKInputController`) must reset client-bound state on reactivation or client-object swap. Cross-app isolation must use explicit `EntityScope` (`Global` vs `App`), never magic empty strings. |
| 7 | **Atomicity & Decay** | Group all SQLite writes from a single commit inside one `with_batch_transaction` block. Ephemeral state must have explicit capacity limits, TTLs, or decay curves. |
| 8 | **Teardown & Tests** | Clean resource teardown on `deactivate` / `destroy`, backed by unit tests covering the happy path **plus** at least one interruption, revert, or boundary counter-example. |

PRs with any unclosed lifecycle edge will receive **Request Changes** until the gap is closed in types and verified in tests.

## Local Verification Before Opening a PR

```bash
cargo +nightly fmt --all
cargo clippy --workspace --lib --bins -- -D warnings
cargo test --workspace --lib
make swift-test
```

## Commit Hygiene

- Write clear, concise English commit messages and PR descriptions.
- Do not include `Co-Authored-By:` trailers or automated tool attribution.
- Do not commit local scratch scripts or build artifacts.
