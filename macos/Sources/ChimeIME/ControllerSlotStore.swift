import Foundation

/// Per-`IMKInputController` runtime slot owning its Rust `sessionId`, last observed caret,
/// marked-text flag, inline-English flag, surrounding-context sync state, and weak client handle.
public struct ChimeControllerSlot {
    public var sessionId: UInt64
    public var lastCaretRect: NSRect
    public var hasObservedCaret: Bool
    public var hadMarkedPreedit: Bool
    public var inInlineEnglishWord: Bool
    public var surroundingSync: ChimeSurroundingSyncState
    public weak var lastClientObject: AnyObject?

    public init(
        sessionId: UInt64,
        lastCaretRect: NSRect,
        hasObservedCaret: Bool = false,
        hadMarkedPreedit: Bool = false,
        inInlineEnglishWord: Bool = false,
        surroundingSync: ChimeSurroundingSyncState = ChimeSurroundingSyncState(),
        lastClientObject: AnyObject? = nil
    ) {
        self.sessionId = sessionId
        self.lastCaretRect = lastCaretRect
        self.hasObservedCaret = hasObservedCaret
        self.hadMarkedPreedit = hadMarkedPreedit
        self.inInlineEnglishWord = inInlineEnglishWord
        self.surroundingSync = surroundingSync
        self.lastClientObject = lastClientObject
    }

    /// Resets transient per-client typing context when a controller reactivates or binds to a
    /// different `IMKTextInput` client object, preventing stale stub-client or inline-English
    /// state from leaking across fields or windows.
    public mutating func resetTransientContext(client: AnyObject?) {
        surroundingSync = ChimeSurroundingSyncState()
        inInlineEnglishWord = false
        lastClientObject = client
    }

    public mutating func recordObservedCaret(_ rect: NSRect) {
        lastCaretRect = rect
        hasObservedCaret = true
    }

    public mutating func noteLocalEmission() {
        surroundingSync.noteLocalEmission()
    }

    public mutating func noteSurroundingContextInvalidated() {
        surroundingSync.noteContextInvalidated()
    }

    /// Consumes the `hasLocalContextSinceReset` flag on a non-candidate-panel mouse click.
    /// Returns `true` only when the Rust session actually holds uninvalidated local context that
    /// must be cleared over FFI; idle clicks return `false` for zero-FFI overhead.
    public mutating func consumeMouseClickInvalidation() -> Bool {
        guard surroundingSync.hasLocalContextSinceReset else { return false }
        surroundingSync.noteContextInvalidated()
        return true
    }
}

/// Lifecycle-closed container for active `IMKInputController` slots.
///
/// Centralizes activation, client-swap transient resets, reactivation without session leaks,
/// active-controller tracking, mouse-click invalidation gating, and teardown so every state
/// transition is unit-testable without live `IMKInputController` or FFI state.
public struct ChimeControllerSlotStore {
    public var activeControllerKey: ObjectIdentifier?
    private var slots: [ObjectIdentifier: ChimeControllerSlot] = [:]

    public init() {}

    public var count: Int {
        slots.count
    }

    public subscript(controllerKey: ObjectIdentifier) -> ChimeControllerSlot? {
        get { slots[controllerKey] }
        set { slots[controllerKey] = newValue }
    }

    /// Resolves the Rust `sessionId` for `controllerKey` (falling back to `activeControllerKey`),
    /// returning `0` if no live slot exists.
    public func sessionId(for controllerKey: ObjectIdentifier? = nil) -> UInt64 {
        guard let key = controllerKey ?? activeControllerKey else { return 0 }
        return slots[key]?.sessionId ?? 0
    }

    /// Ensures an existing slot for `controllerKey` is marked active and detects `IMKTextInput`
    /// client-object swaps. Returns `true` if a slot already existed; returns `false` when the
    /// caller must create and activate a fresh Rust session.
    public mutating func ensureExistingSlot(
        controllerKey: ObjectIdentifier,
        client: AnyObject?
    ) -> Bool {
        activeControllerKey = controllerKey
        guard var existing = slots[controllerKey] else { return false }
        if let client {
            if let prev = existing.lastClientObject, prev !== client {
                existing.resetTransientContext(client: client)
            } else {
                existing.lastClientObject = client
            }
        }
        slots[controllerKey] = existing
        return true
    }

    /// Activates `controllerKey`. If a slot already exists (reactivation after focus switch),
    /// resets transient client/surrounding state in place without leaking a new Rust session.
    /// Otherwise allocates a fresh session via `createSessionId`.
    public mutating func activate(
        controllerKey: ObjectIdentifier,
        client: AnyObject?,
        defaultCaretRect: NSRect,
        createSessionId: () -> UInt64?
    ) {
        activeControllerKey = controllerKey
        if var existing = slots[controllerKey] {
            existing.resetTransientContext(client: client)
            slots[controllerKey] = existing
            return
        }
        guard let sid = createSessionId() else { return }
        slots[controllerKey] = ChimeControllerSlot(
            sessionId: sid,
            lastCaretRect: defaultCaretRect,
            lastClientObject: client
        )
    }

    /// Removes the slot for `controllerKey`, clears `activeControllerKey` if it matched, and
    /// returns the removed `sessionId` (when non-zero) for FFI destruction.
    @discardableResult
    public mutating func deactivate(controllerKey: ObjectIdentifier) -> UInt64? {
        if activeControllerKey == controllerKey {
            activeControllerKey = nil
        }
        guard let slot = slots.removeValue(forKey: controllerKey), slot.sessionId != 0 else {
            return nil
        }
        return slot.sessionId
    }

    public mutating func updateSlot(
        _ controllerKey: ObjectIdentifier,
        _ body: (inout ChimeControllerSlot) -> Void
    ) {
        guard var slot = slots[controllerKey] else { return }
        body(&slot)
        slots[controllerKey] = slot
    }

    /// Gates mouse-down surrounding-context invalidation on `hasLocalContextSinceReset`.
    public mutating func consumeMouseClickInvalidation(for controllerKey: ObjectIdentifier) -> Bool {
        guard var slot = slots[controllerKey] else { return false }
        let shouldSyncClear = slot.consumeMouseClickInvalidation()
        slots[controllerKey] = slot
        return shouldSyncClear
    }
}
