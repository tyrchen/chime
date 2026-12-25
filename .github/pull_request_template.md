## Summary

<!-- Describe the problem, root cause, and architectural approach. Link related issues (`Fixes #...`). -->

## Type System & Boundary Check

- [ ] **No illegal states**: Related fields are grouped into cohesive value types or tagged state machines (no new parallel `Vec`/`String` buffers or magic empty-string sentinels).
- [ ] **Single source of truth**: No cross-layer guessing (e.g., Swift guessing Rust internal state via heuristics); boundaries communicate through explicit typed APIs/traits.
- [ ] **Hot-path performance preserved**: No heap allocations or blocking I/O added to per-keystroke Stage-1/Route-A hot paths.
- [ ] **Scheme & platform coverage**: Verified across Full Pinyin, Shuangpin, English mode, and relevant macOS/iOS host clients.

## Non-Negotiable Standard: Full Lifecycle Closure

Every PR that introduces, mutates, caches, or persists state **MUST** satisfy all 8 lifecycle dimensions (mark `N/A` only if the PR is strictly stateless):

- [ ] **1. Init & First Event**: Slots, sessions, and caches are initialized *before* the first read/write (no read-before-`ensureSlot` ordering bugs).
- [ ] **2. Forward Transitions**: All valid state transitions are explicit and driven by a single owner.
- [ ] **3. Mid-Flight Edits & Cancellation**: Backspace (`Delete`), appending keys mid-partial, `Escape`, `Cmd+*` shortcuts, arrow/page navigation, `Return`, and `Tab` all explicitly invalidate or preserve state as required.
- [ ] **4. All Commit & Special Exits**: Regular commit, step-by-step partial composition, `Emoji`/kaomoji commit, inline English auto-correct, smart punctuation, voice dictation commit, and language-mode toggles (`Shift`/`CapsLock`/`Control`) are all covered.
- [ ] **5. Undo & Revert Symmetry**: Every multi-table or multi-layer write (`user_habits`, `custom_words`, `app_affinity`, RAM entity caches) has a strictly symmetric undo/revert path with zero ghost debris.
- [ ] **6. Reuse, Focus Switch & App Isolation**: Reused controllers/sessions reset stale per-field state when switching focus or `IMKTextInput` client objects; cross-app data uses explicit `EntityScope` (`Global` vs `App`) rather than empty-string conventions.
- [ ] **7. Transaction Atomicity & Decay**: All SQLite writes triggered by one user action live inside a single `with_batch_transaction`; ephemeral caches carry explicit TTL or natural decay bounds.
- [ ] **8. Teardown & Regression Tests**: Clean teardown with zero leaks; tests cover both the happy path **and** at least one interruption, revert, or boundary counter-example.

## Local Verification

- [ ] `cargo +nightly fmt --all -- --check`
- [ ] `cargo clippy --workspace --lib --bins -- -D warnings`
- [ ] `cargo test --workspace --lib`
- [ ] `make swift-test` (required for any macOS/FFI change)
