---- MODULE RefinePool ----
(* The worker pool that runs the refinement candidates side by side, and the
   gate in front of it that keeps fits drawing random numbers out of it.

   Sources:
   - crates/susie-core/src/fit/refine.rs, `candidates`: the pool, and the
     sequential path it takes with fewer than two workers.
   - refine.rs, `refine_step`: its gate sends the candidates to the serial
     loop or to `candidates`, whose returned Vec it takes in order and
     finalizes on the calling thread. Those finalizations are sequential and
     are not modelled past the return.
   - refine.rs, `looped`, which runs every fit of `candidates` with no random
     stream.
   - crates/susie-core/src/fit/mismatch/types.rs and
     crates/susie-core/src/fit/mismatch/mod.rs: `starts_with_ser`,
     `init_update`, and `after_init_update`, which panics when it runs with
     no stream.
   - crates/susie-core/src/rmath/blas.rs: `max_threads` and
     `with_thread_budget`, the thread-local budget each worker runs under.

   Gate. SerStart says that the mode of `model.mismatch` starts with a SER at
   its B (`starts_with_ser`, which the gate calls). Then every candidate's
   first fit, which starts cold (`first_params`), updates effect 1 and takes
   its credible set before its first iteration (`initialize_mismatch` in
   fit/ibss.rs, `after_init_update`). That asks for the caller's stream and may
   draw from it, for purity on a factor matrix (`PreparedCorr::purity`,
   `sample_positions` in post/corr.rs). So the caller fits the
   candidates itself, in index order, on its own stream, each followed by its
   finalizations (the serial loop). The model takes that serial loop as it
   takes the sequential path of `candidates`: one step per candidate, which
   pushes it or leaves by a panic or an Err, either of which drops the Vec.
   Inside `candidates`, on either path, no fit has a stream, so a fit there
   that starts with a SER panics in `after_init_update`. It gets that far
   whenever a correlation cutoff is set (`ss_cs_corr` in fit/finalize.rs), and
   refinement runs only on a fit with credible sets (`workhorse_with` in
   fit/workhorse.rs), which need one.
   The fits decide on the same mode and B as the gate, so one constant stands
   for both. The gate reads data.r_mismatch and the B of
   R_finite_diagnostics, which `finalize` in fit/mismatch/finalize.rs puts on
   the fit; the fits read params.rss.r_mismatch and the reference's B
   (`init_update`). Both modes are opts.r_mismatch of one constructor
   (data/rss.rs; `assemble_mixture_data` in fit/panels/constructor.rs), which
   refinement only struct-updates (`first_params`, `second_params` and the
   `base` of `run_refine`). Both Bs are the constructor's r_finite_b
   (data/rss.rs; `assemble_mixture_data`). A list of panels
   moves its B only in an iteration's omega update (`update_omega` in
   fit/panels/methods.rs), and each fit builds fresh methods in `FitData::run`
   (fit/workhorse.rs) and initializes first.

   Budget. max_threads() returns the calling thread's budget, or the machine's
   parallelism when none is set. The budget is a thread_local (`THREAD_BUDGET`
   in blas.rs), which a scoped worker does not inherit. CallerBudget is the
   caller's, 0 for none; the Python API sets it from its `n_threads` argument
   (`execute` in crates/susie-py/src/bridge.rs). The caller reads max_threads()
   once, before it spawns, and each worker runs its loop under
   budget / workers. A worker that read max_threads() itself
   would get the machine's parallelism.

   Threads. The caller and W = min(Budget, Weights) workers, where Weights is
   weights.len(). With W <= 1 the caller fits every candidate itself, in index
   order. Otherwise it spawns W scoped workers one at a time. A worker claims
   an index with next.fetch_add(1, Relaxed), returns its private `mine` on
   its first claim past the end, and otherwise fits that candidate and pushes
   it. The caller joins the handles in spawn order, appends each worker's
   `mine`, and sorts the result by index.

   Steps. fetch_add is one atomic read-modify-write, so a claim is one step,
   together with the bounds check on the claimed index, which only the
   claiming thread sees. A fit is one unlocked step that ends in a push or a
   panic. A join is one step, enabled only once that worker has returned or
   panicked. join is pthread_join, which waits for the thread to exit and has
   no notification to lose. A missing wake-up would therefore show as a TLC
   deadlock or a violation of CallerReturns, never as a wrong result. There is
   no mutex and no condition variable, and `weights` is read only. The gate
   and the caller's read of max_threads() run before any worker exists, so
   Init takes both.

   Panics. Any fit may panic, on a worker, on the caller's sequential path or
   on the serial loop, where an Err also drops the Vec.
   Scope::spawn panics when the OS cannot start a thread. A worker's panic
   unwinds its closure, which drops its `mine` and restores its budget
   (`with_thread_budget`), and leaves Err in its handle. The caller meets that
   Err at the worker's join and calls resume_unwind, which drops the
   results collected so far. Then, as after a panic while spawning,
   thread::scope waits for every spawned worker, drops the results of the
   handles not joined, and resumes the panic out of `candidates`. A scope whose
   closure returned also waits for every worker. Nothing stops the other
   workers after a panic, so they fit every remaining index first.

   Assumptions.
   - std's thread::scope and join behave as documented. The scope's wait for
     its threads is the guard AllStopped, not modelled through park/unpark.
   - The Relaxed ordering on `next` is not modelled. The read-modify-write
     alone makes each claim unique, and each worker's results reach the
     caller through join, which synchronizes with the worker's exit.
   - Machine >= 1, since `max_threads` falls back to 1 when
     available_parallelism fails, and `with_thread_budget` stores at least 1.
     So 0 never names a set budget, and Budget >= 1. The split
     budget / workers is a constant of each configuration. A worker's restore
     of its budget when it stops is not modelled: a stopped worker starts no
     kernel.
   - A candidate is abstracted to its index. Its data, its two IBSS loops and
     its finalization in refine_step are not modelled. On the serial loop its
     two fits are one step, so a change that sent only the second fits, which
     may also start cold, to the pool is outside the model.

   Ghost variables, read only by the properties: `fits` counts the fits
   started per index, `failed` holds the indices whose fit panicked, and
   `dropped` counts the finished candidates dropped while unwinding.

   Source read at a02711d2ef519e1253ede3f12d94f54e192de110. *)
EXTENDS Naturals, Sequences, FiniteSets

CONSTANTS Weights, CallerBudget, Machine, SerStart
ASSUME /\ Weights \in Nat /\ CallerBudget \in Nat /\ Machine \in Nat \ {0}
       /\ SerStart \in BOOLEAN

\* max_threads() on a thread whose budget is tb, 0 for none.
\* A scoped worker starts with none.
MaxThreads(tb) == IF tb = 0 THEN Machine ELSE tb
\* let budget = blas::max_threads(), read on the caller.
Budget == MaxThreads(CallerBudget)
W == IF Budget < Weights THEN Budget ELSE Weights
Threaded == W >= 2
Workers == IF Threaded THEN 1..W ELSE {}
\* budget / workers, at least one thread (`with_thread_budget`).
WorkerBudget == IF Budget \div W >= 1 THEN Budget \div W ELSE 1
Idx == 0..(Weights - 1)
Ends == {"returned", "unwound"}
\* The caller's pcs inside `candidates`, where no fit has a stream.
InCandidates == {"seq", "spawn", "join", "unwinding", "sort"}
\* The caller fits the candidates itself: the sequential path of `candidates`,
\* or the serial loop on its own stream.
Sequential == {"seq", "serial"}

VARIABLES next,                        \* the AtomicUsize of `candidates`
          wpc, at, mine,               \* each worker's pc, claimed index and results
          cpc, spawned, joined, done,  \* the caller's pc, its handle counts and collected Vec
          fits, failed, dropped        \* ghosts
worker == <<wpc, at, mine>>
caller == <<cpc, spawned, joined, done>>
ghost == <<fits, failed, dropped>>
vars == <<next, worker, caller, ghost>>

Live(w) == wpc[w] \notin {"idle", "returned", "panicked"}
Finished(w) == wpc[w] \in {"returned", "panicked"}
AllStopped == \A w \in Workers : ~Live(w)

Occ(s, i) == Cardinality({k \in DOMAIN s : s[k] = i})
Slots == UNION {{<<w, k>> : k \in DOMAIN mine[w]} : w \in Workers}
InMine(i) == Cardinality({p \in Slots : mine[p[1]][p[2]] = i})
Drop(s) == [i \in Idx |-> dropped[i] + Occ(s, i)]

RECURSIVE Insert(_, _), SortSeq(_)
Insert(x, s) == IF s = <<>> \/ x <= Head(s) THEN <<x>> \o s
                ELSE <<Head(s)>> \o Insert(x, Tail(s))
SortSeq(s) == IF s = <<>> THEN <<>> ELSE Insert(Head(s), SortSeq(Tail(s)))

Init == /\ next = 0
        /\ wpc = [w \in Workers |-> "idle"]
        /\ at = [w \in Workers |-> 0]
        /\ mine = [w \in Workers |-> <<>>]
        \* The SER gate of `refine_step`, then the choice of path in
        \* `candidates`.
        /\ cpc = IF SerStart THEN "serial" ELSE IF Threaded THEN "spawn" ELSE "seq"
        /\ spawned = 0
        /\ joined = 0
        /\ done = <<>>
        /\ fits = [i \in Idx |-> 0]
        /\ failed = {}
        /\ dropped = [i \in Idx |-> 0]

\* The caller fits index Len(done) itself: on the sequential path of
\* `candidates` with no stream, or on the serial loop of `refine_step` on its
\* own. A panic, or on the serial loop an Err, drops the Vec collected so far
\* and leaves.
SeqFit == /\ cpc \in Sequential
          /\ Len(done) < Weights
          /\ fits' = [fits EXCEPT ![Len(done)] = @ + 1]
          /\ \/ /\ done' = Append(done, Len(done))
                /\ UNCHANGED <<cpc, failed, dropped>>
             \/ /\ cpc' = "unwound"
                /\ done' = <<>>
                /\ failed' = failed \cup {Len(done)}
                /\ dropped' = Drop(done)
          /\ UNCHANGED <<next, worker, spawned, joined>>

SeqEnd == /\ cpc \in Sequential
          /\ Len(done) = Weights
          /\ cpc' = "returned"
          /\ UNCHANGED <<next, worker, spawned, joined, done, ghost>>

\* scope.spawn for the next of the W workers. The worker starts at its first
\* claim.
Spawn == /\ cpc = "spawn"
         /\ spawned' = spawned + 1
         /\ wpc' = [wpc EXCEPT ![spawned + 1] = "claim"]
         /\ cpc' = IF spawned + 1 = W THEN "join" ELSE "spawn"
         /\ UNCHANGED <<next, at, mine, joined, done, ghost>>

\* Scope::spawn panics when the OS cannot start a thread, and the scope
\* closure unwinds before any join.
SpawnPanics == /\ cpc = "spawn"
               /\ cpc' = "unwinding"
               /\ UNCHANGED <<next, worker, spawned, joined, done, ghost>>

\* handle.join() on the next handle in spawn order waits for that worker to
\* finish. Ok(mine) appends its results. Err resumes the panic, which drops
\* the Vec collected so far.
Join == /\ cpc = "join"
        /\ joined < W
        /\ Finished(joined + 1)
        /\ joined' = joined + 1
        /\ mine' = [mine EXCEPT ![joined + 1] = <<>>]
        /\ IF wpc[joined + 1] = "panicked"
             THEN /\ cpc' = "unwinding"
                  /\ done' = <<>>
                  /\ dropped' = Drop(done)
             ELSE /\ done' = done \o mine[joined + 1]
                  /\ UNCHANGED <<cpc, dropped>>
        /\ UNCHANGED <<next, wpc, at, spawned, fits, failed>>

\* After the last join the scope closure returns, and thread::scope waits for
\* every spawned worker before `candidates` goes on.
ScopeReturn == /\ cpc = "join" /\ joined = W /\ AllStopped
               /\ cpc' = "sort"
               /\ UNCHANGED <<next, worker, spawned, joined, done, ghost>>

\* The scope closure panicked: thread::scope waits for every spawned worker,
\* drops the results of the handles not joined, and resumes the panic out of
\* `candidates`.
ScopeUnwind == /\ cpc = "unwinding" /\ AllStopped
               /\ cpc' = "unwound"
               /\ mine' = [w \in Workers |-> <<>>]
               /\ dropped' = [i \in Idx |-> dropped[i] + InMine(i)]
               /\ UNCHANGED <<next, wpc, at, spawned, joined, done, fits, failed>>

\* done.sort_by_key(|(at, _)| *at), then the candidates return in that order.
Sort == /\ cpc = "sort"
        /\ done' = SortSeq(done)
        /\ cpc' = "returned"
        /\ UNCHANGED <<next, worker, spawned, joined, ghost>>

\* What a claim of index a does: weights.get(a). Past the end the worker
\* returns `mine`; otherwise it starts fitting a.
Took(w, a) == IF a < Weights
                THEN /\ wpc' = [wpc EXCEPT ![w] = "fit"]
                     /\ at' = [at EXCEPT ![w] = a]
                     /\ fits' = [fits EXCEPT ![a] = @ + 1]
                ELSE /\ wpc' = [wpc EXCEPT ![w] = "returned"]
                     /\ UNCHANGED <<at, fits>>

\* let at = next.fetch_add(1, Ordering::Relaxed).
Claim(w) == /\ wpc[w] = "claim"
            /\ next' = next + 1
            /\ Took(w, next)
            /\ UNCHANGED <<mine, caller, failed, dropped>>

\* candidate(...) returns, and mine.push((at, candidate)).
FitDone(w) == /\ wpc[w] = "fit"
              /\ wpc' = [wpc EXCEPT ![w] = "claim"]
              /\ mine' = [mine EXCEPT ![w] = Append(@, at[w])]
              /\ UNCHANGED <<next, at, caller, ghost>>

\* candidate(...) panics: the closure unwinds, dropping `mine`, and the handle
\* holds Err.
FitPanics(w) == /\ wpc[w] = "fit"
                /\ wpc' = [wpc EXCEPT ![w] = "panicked"]
                /\ mine' = [mine EXCEPT ![w] = <<>>]
                /\ failed' = failed \cup {at[w]}
                /\ dropped' = Drop(mine[w])
                /\ UNCHANGED <<next, at, caller, fits>>

\* Stutter at the end so that termination is not reported as a deadlock.
Done == cpc \in Ends /\ UNCHANGED vars

Caller == SeqFit \/ SeqEnd \/ Spawn \/ SpawnPanics \/ Join \/ ScopeReturn
          \/ ScopeUnwind \/ Sort
Worker(w) == Claim(w) \/ FitDone(w) \/ FitPanics(w)
Next == Caller \/ (\E w \in Workers : Worker(w)) \/ Done

Spec == /\ Init /\ [][Next]_vars
        /\ WF_vars(Caller)
        /\ \A w \in Workers : WF_vars(Worker(w))

----
\* Properties.

\* `next` ends at most W past the end: each worker makes one claim that misses.
TypeOK == /\ next \in 0..(Weights + W)
          /\ wpc \in [Workers -> {"idle", "claim", "fit", "returned", "panicked"}]
          /\ at \in [Workers -> Idx]
          /\ mine \in [Workers -> Seq(Idx)]
          /\ cpc \in InCandidates \cup Sequential \cup Ends
          /\ spawned \in 0..W /\ joined \in 0..spawned
          /\ done \in Seq(Idx)
          /\ fits \in [Idx -> Nat] /\ dropped \in [Idx -> Nat]
          /\ failed \subseteq Idx

\* Each worker's kernels get at least one thread, and the kernel threads of the
\* workers alive at once never exceed the caller's budget.
BudgetSplit == Threaded => /\ WorkerBudget >= 1
                           /\ Cardinality({w \in Workers : Live(w)}) * WorkerBudget <= Budget

\* No index is fitted twice, whatever the interleaving.
NoDoubleFit == \A i \in Idx : fits[i] <= 1

\* A returned Vec follows one fit of every index and holds each index once.
Complete == cpc = "returned" => \A i \in Idx : fits[i] = 1 /\ Occ(done, i) = 1

\* A returned Vec is in index order.
InOrder == cpc = "returned" => \A k \in 1..(Len(done) - 1) : done[k] < done[k + 1]

\* The caller takes a worker's results only once that worker has finished,
\* and sorts or returns them only once every worker has.
NoEarlyRead == /\ \A k \in 1..joined : Finished(k)
               /\ cpc \in {"sort", "returned"} => AllStopped

\* When any fit panics, `candidates` or the serial loop never returns a Vec,
\* partial or whole.
PanicNeverReturns == cpc = "returned" => failed = {}

\* A panic leaves `candidates` only after every worker has stopped.
UnwindAfterStop == cpc = "unwound" => AllStopped

\* Each fit started is in exactly one place: being fitted, failed, in a
\* worker's results or join handle, collected by the caller, or dropped.
Holders(i) == Cardinality({w \in Workers : wpc[w] = "fit" /\ at[w] = i})
              + (IF i \in failed THEN 1 ELSE 0)
              + InMine(i) + Occ(done, i) + dropped[i]
Ownership == \A i \in Idx : Holders(i) = fits[i]

\* No candidate outlives `candidates` except in the returned Vec.
NoLeak == cpc \in Ends => /\ \A w \in Workers : mine[w] = <<>>
                          /\ cpc = "unwound" => done = <<>>

\* A fit that may draw from the caller's stream never runs without it: while
\* there is a candidate and its fits start with a SER, the caller stays out of
\* `candidates`, where each fit runs with no stream (`looped`) and would
\* panic in `Mismatch::after_init_update`.
StreamGate == SerStart /\ Weights > 0 => cpc \notin InCandidates

\* Liveness under weak fairness.
WorkersStop == \A w \in Workers : <>[](~Live(w))
CallerReturns == <>(cpc \in Ends)

----
\* Reachable states the properties depend on.

\* The caller is parked on a join while that worker still runs.
JoinWaits == cpc = "join" /\ joined < W /\ Live(joined + 1)
\* A worker found no index to fit and waits to be joined.
EmptyHandle == \E w \in Workers : w > joined /\ wpc[w] = "returned" /\ mine[w] = <<>>
\* A later worker panicked, and the caller cannot see it until an earlier
\* worker, still running, is joined.
PanicUnseen == /\ cpc = "join" /\ joined < W /\ Live(joined + 1)
               /\ \E w \in Workers : w > joined + 1 /\ wpc[w] = "panicked"
\* The joined results are out of index order, so the sort matters.
OutOfOrder == cpc = "sort" /\ done # SortSeq(done)
\* A join's panic waits in the scope for a worker that still runs.
PanicWaits == cpc = "unwinding" /\ joined > 0 /\ \E w \in Workers : Live(w)
\* Spawning panicked while a spawned worker still runs.
SpawnPanicWaits == cpc = "unwinding" /\ spawned < W /\ \E w \in Workers : Live(w)
\* A panic dropped candidates that had finished.
FinishedDropped == cpc = "unwound" /\ \E i \in Idx : dropped[i] > 0
\* The serial loop has fitted a candidate on the caller's stream.
OnStream == cpc = "serial" /\ done # <<>>
\* Every worker is alive at once, so their budgets add up to the most.
AllAlive == Threaded /\ \A w \in Workers : Live(w)
====
