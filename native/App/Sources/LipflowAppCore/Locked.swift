import Foundation

/// A value shared between the main thread, the camera queue and the model queue.
public final class Locked<Value>: @unchecked Sendable {
    private var value: Value
    private let lock = NSLock()

    public init(_ value: Value) {
        self.value = value
    }

    public func get() -> Value {
        lock.lock()
        defer { lock.unlock() }
        return value
    }

    public func set(_ newValue: Value) {
        lock.lock()
        value = newValue
        lock.unlock()
    }

    @discardableResult
    public func mutate<Result>(_ body: (inout Value) throws -> Result) rethrows -> Result {
        lock.lock()
        defer { lock.unlock() }
        return try body(&value)
    }
}

/// Bumps on every start, stop and cancel, so work queued for an older dictation (a live preview
/// still waiting for the model) can tell it is stale and drop its result. Same idea as `session`
/// in `lipflow/app.py`.
public final class SessionClock: @unchecked Sendable {
    private let value = Locked(0)

    public init() {}

    public var current: Int { value.get() }

    @discardableResult
    public func bump() -> Int {
        value.mutate { v -> Int in
            v += 1
            return v
        }
    }
}
