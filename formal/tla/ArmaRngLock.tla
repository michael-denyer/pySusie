---- MODULE ArmaRngLock ----
(* The lock on the extension's one Armadillo generator, and the interpreter
   lock (GIL) around it, for N Python threads that each make one call.

   The model follows:
   - crates/susie-py/src/mrash.rs, `static ARMA_RNG: Mutex<Option<ArmaRng>>`
     and `with_arma_rng`, the only code that locks it. On a poisoned mutex
     `lock()` returns Err and `into_inner` takes the guard from it.
   - mrash.rs, `mr_ash`: `MatArg::extract` and `update_order` read the
     arguments with the GIL, then the job runs inside `outcome` and ends in a
     `match` on the order. With `update_order = "random"` (Fit) the job takes
     the lock, and holds it for the whole of `mrash::mr_ash`: the draws and the
     fit after them. With no order or a listed one (FixedFit) the job runs
     without a generator and never calls `with_arma_rng`.
   - mrash.rs, `_arma_reset` (Reset) and `_arma_random_order` (Order),
     available with the parity-harness feature. pyo3 extracts the
     arguments with the GIL, then `py.detach` releases it around `with_arma_rng`.
     The Order's list is built after `detach` has taken the GIL back.
   - crates/susie-py/src/bridge.rs, `outcome`: `py.detach` releases the GIL
     for the job, `catch_unwind` inside it catches a panic, and the result
     dict is built after `detach` has taken the GIL back.
   - crates/susie-core/src/rmath/arma/rng.rs: the stream position `drawn`, which
     each `next_u64` moves on by one, and `random_order`.
     crates/susie-core/src/mrash/fit.rs: a random-order fit draws p * max_iter
     values, by `random_order` or, when `prepare` fails, by `discard`. A fit
     that stops earlier draws none, and a fit with a fixed order draws none
     (`draws` is 0 and `random_order` is not called).

   Key assumption: no code that runs under the lock can take the GIL. The
   Fit's critical section is the closure that `mr_ash` hands to
   `with_arma_rng`, which calls only `mrash::mr_ash` in susie-core. susie-core
   has no pyo3 dependency: its only dependency is susie-lapack, which has none
   (crates/susie-core/Cargo.toml, Cargo.lock). susie-py calls `Python::attach`
   only for the prior hooks of `susie_workhorse` (`PythonHooks::call` in
   crates/susie-py/src/ibss.rs), which `mr_ash` does not take. The
   critical sections of `_arma_reset` and `_arma_random_order` call no Python
   API either. So no thread re-enters Python, or releases the GIL, while it
   holds the lock.

   Other assumptions:
   - Each thread makes one call, whose kind is drawn from Kinds. A call that
     never takes the guard cannot reach the shared stream: the static is
     private to mrash.rs and `with_arma_rng` is its only user. FixedFit is the
     one such call the model keeps, because it shares `mr_ash` with the Fit.
     The others (`mr_ash_rss`, `predict`, the order helpers) take the same GIL
     steps and are left out. So is a random-order `mr_ash` whose arguments fail
     before the job reaches `with_arma_rng`: from `MatArg::extract` or
     `update_order`, with the GIL, it returns from extract, and from
     `check_arguments` or `MatView::matrix` it exits the detached job without
     the lock.
   - A Fit or an Order draws a number of values taken from Draws. It draws
     one value per step, so another thread could step between two draws if
     the lock let it. 0 stands for a Fit that stops before it draws
     (mrash/fit.rs) and for an Order with p * numiter = 0.
   - The exact count is not modelled: it is a property of one call, and the
     lock's properties hold for every count in Draws. A random-order fit
     draws p * max_iter values by `random_order` (mrash/fit.rs), the
     same count by `discard` when `prepare` fails, and none on the
     earlier returns; an Order draws p * numiter (rng.rs).
     Rust unit tests in mrash/tests.rs, rmath/arma/rng.rs, and
     crates/susie-core/tests/armadillo_refusal.rs check it.
   - A Fit or an Order may panic at any point while it holds the lock. A Fit
     can panic in the fit itself. An Order can panic when
     `Vec::with_capacity(p * numiter)` overflows (rng.rs). The guard
     drops while unwinding, which poisons the mutex and unlocks it. A Fit's
     panic is caught by `catch_unwind` in `outcome`. An Order's panic is
     caught by pyo3's trampoline (pyo3 0.30.1 src/impl_/trampoline.rs:315),
     which raises PanicException after `detach` has taken the GIL back
     (pyo3 0.30.1 src/internal/state.rs:301-305). Panics get no fairness. A failed
     allocation aborts the process, and that is not modelled. A Reset
     (`*rng = ArmaRng::new()`) cannot panic. A FixedFit's panic is caught
     by `catch_unwind` with no guard alive, and leads where its job does.
   - After a panic under the lock, the next `lock()` returns Err and
     `with_arma_rng` takes the guard from it. `get_or_insert_with` then hands
     on the generator the panicking call left, so the next holder continues
     the stream from that call's last draw, part-way through its block if it
     panicked there. No code calls `clear_poison`, so `poisoned` stays TRUE
     and every later call takes this path. StreamCountsSinceReset checks the
     position, and PoisonDoesNotWedge that the guard is handed on.
   - A panic while a thread holds the GIL and no guard is not modelled: at
     extract (pyo3's argument extraction, `MatArg::extract` and
     `update_order`), at build (`finish_outcome` in bridge.rs and `fill_fit` in
     mrash.rs) or at ret (the `Vec<usize>` of `_arma_random_order` turned into
     a list). The guard drops inside `detach`, so none is alive there. pyo3's
     trampoline catches the panic with the thread still attached (pyo3 0.30.1
     src/impl_/trampoline.rs:310-315), and the call returns to Python with
     the GIL, as Return does. Such a panic changes no lock and no stream
     position; it only ends a call early, at extract before it reaches the
     lock. An Order whose `p * numiter` is past `usize` raises ValueError
     there too, before the lock and any draw (`checked_mul` in
     `_arma_random_order`).
   - `gil` is the GIL's owner. A thread takes the GIL on entry and when
     `detach` returns, and keeps it while it runs Rust code outside
     `detach`. CPython's switch interval cannot take the GIL from a thread
     that is blocked in `Mutex::lock`. UseGil = FALSE is the free-threaded
     build: PyO3 0.30's `#[pymodule]` declares that the module does not use
     the GIL, and an abi3 build for that interpreter falls back to a
     version-specific one. There the GIL steps take nothing. The
     stop-the-world pauses of that build are not modelled.
   - `sinceReset` is a history variable that no step reads: the number of
     values drawn since the last Reset, or since the process started with
     a fresh generator (`get_or_insert_with(ArmaRng::new)` in `with_arma_rng`).
     StreamCountsSinceReset compares the stream position with it.
   - `mutex` is the mutex's actual owner. The frames that hold its guard are
     the pc values in GuardPcs. The two disagree only if an unwind leaves the
     lock held, which the guard's Drop rules out. MutexMatchesFrames checks
     that they agree.

   No condition variable is involved, so no wakeup can be lost. A thread
   blocked on the GIL or the mutex waits for the owner to become NoThread.
   A hang shows as a TLC deadlock, or as a violation of AllReturn.

   Source read at a02711d2ef519e1253ede3f12d94f54e192de110. *)
EXTENDS Naturals

CONSTANTS N, Kinds, Draws, UseGil

ASSUME /\ N \in Nat \ {0}
       /\ Kinds \subseteq {"Fit", "FixedFit", "Reset", "Order"} /\ Kinds # {}
       /\ Draws \subseteq Nat /\ Draws # {}
       /\ UseGil \in BOOLEAN

Threads == 1..N
NoThread == 0
Max(S) == CHOOSE m \in S : \A x \in S : x <= m
MaxDrawn == N * Max(Draws)
Pcs == {"idle", "extract", "lock", "job", "draw", "reset", "reattach", "build", "ret", "done"}
\* The calls that build a result dict, with the GIL, after the job.
Fits == {"Fit", "FixedFit"}

VARIABLES kind, want, pc, mine, base, gil, mutex, poisoned, drawn, sinceReset
\* What each thread calls, fixed by Init: its kind and how many values it draws.
calls == <<kind, want>>
\* Each thread's frame: where it is, how many values it has drawn, and the
\* stream position of its first draw.
frames == <<pc, mine, base>>
locks == <<gil, mutex, poisoned>>
\* The stream position, and the history variable that counts the draws since
\* the last Reset.
stream == <<drawn, sinceReset>>
vars == <<calls, frames, locks, stream>>

\* The frames that hold the guard of ARMA_RNG.
GuardPcs == {"draw", "reset"}
\* The frames that hold the GIL: every call drops it inside `detach`.
HoldsGil(t) == pc[t] \in {"extract", "build", "ret"}
\* The call has left `with_arma_rng`.
Left(t) == pc[t] \in {"reattach", "build", "ret", "done"}
\* The call has drawn part of its block and is still under `with_arma_rng`.
BlockOpen(t) == 0 < mine[t] /\ mine[t] < want[t] /\ ~Left(t)

\* How many values a call may draw from the shared stream: a Reset and a
\* FixedFit draw none.
Wants(t) == IF kind[t] \in {"Reset", "FixedFit"} THEN {0} ELSE Draws

\* Where a call goes once `detach` has released the GIL: a FixedFit to its job
\* on its own generator, every other call to wait for the lock.
AfterDetach(t) == IF kind[t] = "FixedFit" THEN "job" ELSE "lock"

\* Taking the GIL waits until no other thread holds it. A thread that already
\* holds it keeps it, as pyo3's attach does.
TakeGil(t) == IF UseGil THEN gil \in {NoThread, t} /\ gil' = t ELSE UNCHANGED gil
DropGil == IF UseGil THEN gil' = NoThread ELSE UNCHANGED gil
Goto(t, p) == pc' = [pc EXCEPT ![t] = p]

Init == /\ kind \in [Threads -> Kinds]
        /\ want \in {w \in [Threads -> Draws \cup {0}] :
                       \A t \in Threads : w[t] \in Wants(t)}
        /\ pc = [t \in Threads |-> "idle"]
        /\ mine = [t \in Threads |-> 0]
        /\ base = [t \in Threads |-> 0]
        /\ gil = NoThread
        /\ mutex = NoThread
        /\ poisoned = FALSE
        /\ drawn = 0
        /\ sinceReset = 0

\* Python calls the extension, which takes the GIL. pyo3 extracts the
\* arguments with it, and a Fit also parses them in `mr_ash`.
Enter(t) == /\ pc[t] = "idle"
            /\ TakeGil(t)
            /\ Goto(t, "extract")
            /\ UNCHANGED <<calls, mine, base, mutex, poisoned, stream>>

\* `py.detach` releases the GIL: a Fit's and a FixedFit's in `outcome`, a
\* Reset's and an Order's around `with_arma_rng`.
Detach(t) == /\ pc[t] = "extract"
             /\ DropGil
             /\ Goto(t, AfterDetach(t))
             /\ UNCHANGED <<calls, mine, base, mutex, poisoned, stream>>

\* A FixedFit runs with UpdateOrder::Sequential or UpdateOrder::Listed. It
\* touches only the thread's own data.
OwnJob(t) == /\ pc[t] = "job"
             /\ Goto(t, "reattach")
             /\ UNCHANGED <<calls, mine, base, locks, stream>>

\* `ARMA_RNG.lock()` blocks while another thread holds the mutex. On a
\* poisoned mutex it returns Err, and `with_arma_rng` takes the guard from
\* the error.
Lock(t) == /\ pc[t] = "lock"
           /\ mutex = NoThread
           /\ mutex' = t
           /\ Goto(t, IF kind[t] = "Reset" THEN "reset" ELSE "draw")
           /\ UNCHANGED <<calls, mine, base, gil, poisoned, stream>>

\* One `ArmaRng::next_u64` moves the stream on by one value.
Draw(t) == /\ pc[t] = "draw"
           /\ mine[t] < want[t]
           /\ drawn' = drawn + 1
           /\ sinceReset' = sinceReset + 1
           /\ mine' = [mine EXCEPT ![t] = @ + 1]
           /\ base' = IF mine[t] = 0 THEN [base EXCEPT ![t] = drawn] ELSE base
           /\ UNCHANGED <<calls, pc, locks>>

\* A panic under the lock. The guard drops while unwinding, which poisons the
\* mutex and unlocks it; `catch_unwind` or pyo3's trampoline catches it.
Panic(t) == /\ pc[t] = "draw"
            /\ poisoned' = TRUE
            /\ mutex' = NoThread
            /\ Goto(t, "reattach")
            /\ UNCHANGED <<calls, mine, base, gil, stream>>

\* `_arma_reset` puts a new generator at the start of the stream, and the
\* guard drops.
ResetStream(t) == /\ pc[t] = "reset"
                  /\ drawn' = 0
                  /\ sinceReset' = 0
                  /\ mutex' = NoThread
                  /\ Goto(t, "reattach")
                  /\ UNCHANGED <<calls, mine, base, gil, poisoned>>

\* The guard drops at the end of `with_arma_rng`, still inside `detach`. For
\* a Fit that is after the whole fit.
Unlock(t) == /\ pc[t] = "draw"
             /\ mine[t] = want[t]
             /\ mutex' = NoThread
             /\ Goto(t, "reattach")
             /\ UNCHANGED <<calls, mine, base, gil, poisoned, stream>>

\* `detach` returns once it has taken the GIL back.
Reattach(t) == /\ pc[t] = "reattach"
               /\ TakeGil(t)
               /\ Goto(t, IF kind[t] \in Fits THEN "build" ELSE "ret")
               /\ UNCHANGED <<calls, mine, base, mutex, poisoned, stream>>

\* The call returns to Python, which releases the GIL. A fit returns after it
\* builds its dict (`fill_fit`), an Order after pyo3 builds its list.
Return(t) == /\ pc[t] \in {"build", "ret"}
             /\ DropGil
             /\ Goto(t, "done")
             /\ UNCHANGED <<calls, mine, base, mutex, poisoned, stream>>

\* A thread's steps that fairness covers: every step but a panic.
Fair(t) == \/ Enter(t) \/ Detach(t) \/ OwnJob(t) \/ Lock(t) \/ Draw(t)
           \/ Unlock(t) \/ ResetStream(t) \/ Reattach(t) \/ Return(t)

Terminated == \A t \in Threads : pc[t] = "done"

\* Stutter at the end so that termination is not reported as a deadlock.
Done == Terminated /\ UNCHANGED vars

Next == (\E t \in Threads : Fair(t) \/ Panic(t)) \/ Done

Spec == Init /\ [][Next]_vars /\ \A t \in Threads : WF_vars(Fair(t))

TypeOK == /\ kind \in [Threads -> Kinds]
          /\ want \in [Threads -> Draws \cup {0}]
          /\ pc \in [Threads -> Pcs]
          /\ \A t \in Threads : mine[t] \in 0..want[t]
          /\ base \in [Threads -> 0..MaxDrawn]
          /\ gil \in Threads \cup {NoThread}
          /\ mutex \in Threads \cup {NoThread}
          /\ poisoned \in BOOLEAN
          /\ drawn \in 0..MaxDrawn
          /\ sinceReset \in 0..MaxDrawn

\* The mutex is held by exactly the frame that holds its guard.
MutexMatchesFrames == \A t \in Threads : mutex = t <=> pc[t] \in GuardPcs

\* With the GIL on, it is held by exactly the frame that runs with it.
GilMatchesFrames == \A t \in Threads : gil = t <=> UseGil /\ HoldsGil(t)

\* Each Fit's and each Order's draws are one contiguous block of the stream:
\* from its first draw on, no other call draws or resets until its last.
Contiguous == \A t \in Threads : BlockOpen(t) => drawn = base[t] + mine[t]

\* No call waits for the mutex while it holds the GIL. A random-order fit holds
\* the mutex for the whole fit, so such a call would stop every other Python
\* thread until the fit ends.
NoGilWhileWaiting == \A t \in Threads : pc[t] = "lock" => gil # t

\* The stream position is the number of values drawn since the last Reset. So
\* the call after a Reset starts at position 0 (`_arma_reset`), and nothing but
\* a draw moves the stream: not taking the lock, not recovering it from a
\* panic, which keeps the panicking call's draws (`with_arma_rng`), and not a
\* FixedFit.
StreamCountsSinceReset == drawn = sinceReset

\* A FixedFit never waits for or holds ARMA_RNG: it neither queues behind a
\* random-order fit that holds the lock for its whole run, nor reaches the
\* shared stream.
FixedFitOffLock == \A t \in Threads : kind[t] = "FixedFit" => pc[t] \notin {"lock"} \cup GuardPcs

\* Every call returns.
AllReturn == \A t \in Threads : <>(pc[t] = "done")

\* A call that waits for a poisoned mutex still gets its guard.
PoisonDoesNotWedge == \A t \in Threads : (poisoned /\ pc[t] = "lock") ~> (mutex = t)

\* Reachable states the properties depend on.
\* A call waits for the mutex after an earlier call panicked under it.
PoisonedWaiter == poisoned /\ \E t \in Threads : pc[t] = "lock"
\* A call waits for the mutex while another is in the middle of its block.
BlockContested == \E t, u \in Threads : t # u /\ BlockOpen(t) /\ pc[u] = "lock"
\* A Fit has left the lock and waits for the GIL that another thread holds.
FitAwaitsGil == \E t \in Threads : kind[t] = "Fit" /\ pc[t] = "reattach" /\ gil # NoThread
\* A Reset waits for the mutex while a Fit holds it, the wait that
\* NoGilWhileWaiting keeps off the GIL.
ResetAwaitsFit == \E t, u \in Threads : /\ kind[t] = "Reset" /\ pc[t] = "lock"
                                        /\ kind[u] = "Fit" /\ mutex = u
\* A Reset holds the guard of a stream that earlier draws have moved on.
ResetMovedStream == \E t \in Threads : kind[t] = "Reset" /\ pc[t] = "reset" /\ drawn > 0
\* A call holds the guard after a panic stopped another call part-way through
\* its block.
PartialBlockHandedOn == \E t, u \in Threads : /\ t # u /\ mutex = t
                                              /\ 0 < mine[u] /\ mine[u] < want[u] /\ Left(u)
\* A FixedFit runs its job while a random-order fit holds the lock.
FixedFitBesideHolder == \E t, u \in Threads : /\ kind[t] = "FixedFit" /\ pc[t] = "job"
                                              /\ kind[u] = "Fit" /\ mutex = u
====
