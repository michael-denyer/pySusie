---- MODULE LdEigen ----
(* The decomposition that a Python `LD` object computes on first use, the
   lock that guards it, and the interpreter lock (GIL) around the Rust call
   that computes it, for N Python threads that share one LD and its copy.

   Source read at d09c5181ccbd64a2a9de9a43ba46057f9796841c.

   The model follows:
   - python/pysusie/_ld.py:30-126, class `LD`:
     - `__init__` (54-68) sets `_supplied` and `_eigen`, which holds the
       decomposition the caller supplied, as `tools/parity_py/susie_parity/golden.py` does with
       `LD(matrix, eigen=eigen)`, or None, and creates `_eigen_lock =
       threading.Lock()`. Supplied = TRUE starts the original with a
       supplied decomposition, whose id Given no attempt has.
     - `__getstate__` (70-80) copies `__dict__` without the lock, and
       `__setstate__` (82-89) restores it and creates a fresh lock.
       `copy.copy`, `copy.deepcopy` and a pickle round trip all go through
       them (python/tests/test_api_boundaries.py).
     - `computed` (96-101): one unlocked read of `_eigen`. It takes no lock.
     - `eigen` (103-116): the unlocked `if self._eigen is None` (106), `with
       self._eigen_lock` (107), the second check under the lock (108),
       `np.asfortranarray` (110-111), `_core.eigen_symmetric` (112), `raise
       _error(outcome)` when its status is not "ok" (113-114), the store
       `self._eigen = Eigen(...)` (115), and the unlocked `return
       self._eigen` (116).
   - The callers of `LD.eigen`, each through `_decomposition`
     (_ld.py:118-126), which turns a ValueError into "no decomposition" and
     lets every other exception through: `core_inputs`
     (python/pysusie/_reference.py:54-70), from `susie_rss` (_fit.py:542) and
     `susie_rss_lambda` (_fit.py:673); `_ld` (_ld.py:129-133), from
     `estimate_s_rss` (_ld.py:160) and `kriging_rss` (_ld.py:202); and
     `tools/parity_py/susie_parity/`, on an LD of its own. `fit_loci`
     (_fit.py:862-913) runs the bodies of those fits for its loci on a
     ThreadPoolExecutor, so loci that share one LD read it from several
     threads at once. No caller in python/pysusie reads `computed`; it is
     public API.
     `core_inputs` makes no call when the fit reads no decomposition (59),
     and `_decomposition` returns before reading `eigen` when the
     decomposition was supplied and the caller never reads one (119-120,
     `susie_rss_lambda`). `_supplied` is set once, in `__init__` (56), and
     `__getstate__` copies it with `_eigen`, so that branch reads a constant
     and decides only whether a call is made. A thread that makes no call
     covers it, and `_supplied` is not a variable.
   - crates/susie-py/src/diag.rs:49-68, `eigen_symmetric`, registered in
     crates/susie-py/src/lib.rs:570. pyo3 extracts the argument with the GIL
     (`MatArg::extract`, crates/susie-py/src/input.rs:141). Then `outcome`
     (crates/susie-py/src/bridge.rs:175-192) runs the job inside `py.detach`
     (185), which releases the GIL, and inside `catch_unwind` (187), so a
     panic comes back as the status "panic". The result dict is built after
     `detach` has taken the GIL back (`finish_outcome`, bridge.rs:212). The
     job is susie_core::rmath::lapack::eigen_symmetric
     (crates/susie-core/src/rmath/lapack.rs:212-232), which calls the
     vendored LAPACK `dsyevr` through susie_lapack::dsyevr_all
     (crates/susie-lapack/src/eigen.rs:56).

   Other locks on this path. The job takes none. lapack.rs and susie-lapack
   reach neither ARMA_RNG (crates/susie-py/src/mrash.rs:29, which only
   `with_arma_rng` (35) locks) nor the thread budget of
   crates/susie-core/src/rmath/blas.rs. Whether two concurrent `dsyevr`
   calls share static Fortran storage is not modelled. The one
   other lock is numpy 0.30.0's borrow table (`BorrowFlags`, a std Mutex,
   numpy src/borrow/shared.rs:260), which `PyReadonlyArray2` takes for a
   moment at extract and at drop. Both happen while the thread is attached,
   never across `detach`, and nothing else is locked or run in Python while
   it is held. It is a leaf lock and is left out.

   Exceptions under `_eigen_lock`. Each of these leaves the with-block, and
   `with` releases the lock on the way out: a MemoryError from
   `np.asfortranarray` (_ld.py:111); a TypeError or ValueError from
   `MatArg::extract` (input.rs:141); the status "stop" (lapack.rs,
   such as a NaN entry), "invalid" or "panic", which `_error`
   (_marshal.py:381-388) turns into the exception raised at 114; a PyErr
   from `result_status` (output.rs:680) or `fill` while `finish_outcome`
   builds the dict, or a Rust panic there, which pyo3 raises as
   PanicException; and a MemoryError while `Eigen(...)` is built (115). The
   model folds them all into the outcome of the job: an object's k-th
   attempt fails when k is in FailAt. A Rust allocation failure aborts the
   process and is not modelled.

   Which exception a failure raises is not modelled. `_error` turns
   "unsupported" into NotImplementedError, "panic" into SusieInternalError
   and every other status into ValueError. This job never gives
   "unsupported". It gives "invalid" only from `MatView::matrix`
   (input.rs:287-304) for a non-numeric array, or from `Matrix::new`
   (crates/susie-core/src/data/robj.rs:560-589) for a length or names
   mismatch, and the float64 array without names that `eigen` passes
   produces neither. Every type leaves through the same `raise` at
   `_ld.py:114`, so the release of the lock and the fresh attempt by the
   next call do not depend on it. After the lock is released,
   `_decomposition` (_ld.py:121-125) turns a ValueError into "no
   decomposition" and lets every other exception through. `fit_loci` leaves
   its `with` block only once every locus has finished (_fit.py:907-908),
   then takes the outcomes in locus order (910-912): a worker's exception,
   which `concurrent.futures` keeps whatever its type, PanicException
   (a BaseException, pyo3 0.30.1 src/panic.rs:11-16) included, is raised at
   its locus's turn, and `_finish` raises a failed outcome's error, each
   after the messages of the loci before it. Both decide from the exception
   alone in the calling thread's own frame and touch no shared state, so the
   routing is a sequential function of the status that the interleavings
   here cannot change. The tests check its ValueError branch through `LD`
   (`test_rss_diagnostics_and_mismatch.py`, `test_api_boundaries.py`) and the
   "panic" and "unsupported" mappings elsewhere (`test_layouts_and_messages.py`),
   but no test sends a "panic" or "unsupported" through `_decomposition`.

   Assumptions.
   - Each thread makes up to Calls calls. Each is `eigen` or `computed` on
     the original or, once it exists, the copy, or `copy`, which makes the
     one copy of the original. A thread may stop calling at any point, so
     starting a call has no fairness.
   - One load or store of `_eigen` is one atomic step, and the `Eigen` and
     its frozen arrays are built before the store publishes them. The GIL
     gives this on the standard build. On the free-threaded build it is
     assumed of CPython's attribute access, not checked here, as is that
     `__dict__.copy()` in `__getstate__` is one atomic read. A step that touches
     only the thread's own data, such as `np.asfortranarray` or building the
     `Eigen`, is merged into the next shared step.
   - `gil` is the GIL's owner while a thread runs C code that holds it
     across a step: pyo3 extracting the argument (pc "detach") and building
     the dict (pc "fill"). Python code can lose the GIL between any two
     bytecodes, so a Python step needs the GIL free or its own and keeps it
     only for that step. `threading.Lock.acquire` releases the GIL while it
     blocks and takes it back once it has the lock: the waiter ("acquire")
     holds no GIL, and its next Python step waits for the GIL. Lock has no
     GIL guard, so a thread may also take a free lock while another thread
     holds the GIL. On the real fast path, which tries the lock with the
     GIL, that cannot happen. The extra behaviours only over-approximate,
     so the safety properties still hold for the code. UseGil =
     FALSE is the free-threaded build. PyO3 0.30's `#[pymodule]` declares
     that the module does not use the GIL (`gil_used` defaults to false),
     and an abi3 build for that interpreter falls back to a version-specific
     one, so there the GIL steps take nothing. The stop-the-world pauses of
     that build are not modelled.
   - `owner` is each lock's actual owner. The frames that hold it are the
     pcs in LockedPcs. They could disagree only if a frame left the
     with-block without `__exit__`. LockMatchesFrames checks that they agree.
   - The copy is a second LD with its own `_eigen` and the lock id that
     `__setstate__` made. A copy may be made while the original's lock is
     held, and its `_eigen` starts as the snapshot that `__getstate__` read.
     That snapshot shares the original's Eigen id: a deepcopy or a pickle
     holds an equal but distinct object, which the model does not tell
     apart. A pickle loaded in another process is the same as far as either
     object is concerned.
   - No array a call reads changes while it reads it. The model treats the
     LD's matrix and each Eigen as values that never change, and has no
     writer, so it cannot check this. `__init__` keeps a float64 or float32
     matrix without copying it, and the docstring (_ld.py:38-39) only asks
     callers not to change it. A computed Eigen's arrays are made read-only
     as the result dict is built (`freeze`, crates/susie-py/src/output.rs:21-26,
     through `output::array` and `output::matrix` at diag.rs:64-65) before
     the store publishes them, so the loci threads that share them (`fit_loci`
     _fit.py:907-908, `core_inputs` _reference.py:60, read by `read_eigen`,
     diag.rs:26-47, which borrows them and copies them) cannot write through
     them unless something resets the flag. A supplied Eigen's arrays are not
     frozen (_ld.py:64-66 never call `_frozen`), and `_vector` and `_matrix`
     keep a caller's numpy array without copying it when its dtype, layout
     and alignment already suit them (python/pysusie/_marshal.py:198-203,
     263-269, with `_aligned` at 131-133). For them, as for the matrix, the
     guarantee rests with the caller.
   - Ghost variables, read only by the properties: `nid` numbers the
     attempts, `ran` holds each object's attempts, `failed` the attempts
     that failed, `built` the Eigen objects built from a successful
     attempt, and `heldAtRead` whether the object's lock had an owner when
     the thread's last `computed` read `_eigen`.

   No condition variable is involved, so no wakeup can be lost. A waiter
   blocks until the lock's owner is NoThread, and a hang shows as a TLC
   deadlock or as a violation of CallsReturn. *)
EXTENDS Naturals, FiniteSets

CONSTANTS N, Calls, Kinds, FailAt, UseGil, Supplied

ASSUME /\ N \in Nat \ {0}
       /\ Calls \in Nat
       /\ Kinds \subseteq {"eigen", "computed", "copy"} /\ "eigen" \in Kinds
       /\ FailAt \subseteq Nat \ {0}
       /\ UseGil \in BOOLEAN
       /\ Supplied \in BOOLEAN

Threads == 1..N
NoThread == 0
Objects == {"orig", "copy"}
\* The original's lock and the one `__setstate__` makes for the copy.
Locks == {1, 2}
NoLock == 0
\* A call makes at most one attempt, so the attempts are numbered 1..MaxRuns.
MaxRuns == N * Calls
Ids == 1..MaxRuns
\* `_eigen` is None.
NoEigen == 0
\* The decomposition the caller supplied to `__init__`, an id no attempt has.
Given == MaxRuns + 1
Supply == IF Supplied THEN {Given} ELSE {}
Eigens == {NoEigen} \cup Ids \cup Supply
Pcs == {"idle", "acquire", "recheck", "call", "detach", "compute", "reattach",
        "fill", "status", "exit", "ret"}
\* The frames inside `with self._eigen_lock` (_ld.py:107-115).
LockedPcs == {"recheck", "call", "detach", "compute", "reattach", "fill", "status", "exit"}
\* The frames in C code that holds the GIL across a step.
GilPcs == {"detach", "fill"}

VARIABLES pc, obj, left, mine,   \* each thread's frame: its attempt is `mine`
          how, res, told,        \* what the thread's last call gave back
          eig, lockOf, made,     \* each object's `_eigen` and lock, and whether the copy exists
          owner, gil,            \* each lock's owner, and the GIL's
          nid, ran, failed, built, heldAtRead
frames == <<pc, obj, left, mine>>
results == <<how, res, told>>
objects == <<eig, lockOf, made>>
locks == <<owner, gil>>
ghost == <<nid, ran, failed, built, heldAtRead>>
vars == <<frames, results, objects, locks, ghost>>

LockOf(t) == lockOf[obj[t]]
Live == IF made THEN Objects ELSE {"orig"}

\* A Python step needs the GIL on the standard build, and may lose it before the next bytecode.
Py(t) == ~UseGil \/ gil \in {NoThread, t}
\* C code that holds the GIL across steps. A thread that already holds it keeps it.
TakeGil(t) == IF UseGil THEN gil \in {NoThread, t} /\ gil' = t ELSE UNCHANGED gil
DropGil == IF UseGil THEN gil' = NoThread ELSE UNCHANGED gil
Goto(t, p) == pc' = [pc EXCEPT ![t] = p]
\* `__exit__` of `with self._eigen_lock` releases the lock.
Release(t) == owner' = [owner EXCEPT ![LockOf(t)] = NoThread]

Init == /\ pc = [t \in Threads |-> "idle"]
        /\ obj = [t \in Threads |-> "orig"]
        /\ left = [t \in Threads |-> Calls]
        /\ mine = [t \in Threads |-> 0]
        /\ how = [t \in Threads |-> "none"]
        /\ res = [t \in Threads |-> NoEigen]
        /\ told = [t \in Threads |-> FALSE]
        /\ eig = [o \in Objects |-> IF o = "orig" /\ Supplied THEN Given ELSE NoEigen]
        /\ lockOf = [o \in Objects |-> IF o = "orig" THEN 1 ELSE NoLock]
        /\ made = FALSE
        /\ owner = [l \in Locks |-> NoThread]
        /\ gil = NoThread
        /\ nid = 0
        /\ ran = [o \in Objects |-> {}]
        /\ failed = {}
        /\ built = {}
        /\ heldAtRead = [t \in Threads |-> FALSE]

\* An idle thread with a call left can start it, in Python.
CanBegin(t) == pc[t] = "idle" /\ left[t] > 0 /\ Py(t)
Begin(t) == /\ CanBegin(t)
            /\ left' = [left EXCEPT ![t] = @ - 1]
            /\ mine' = [mine EXCEPT ![t] = 0]

\* `ld.eigen` and its unlocked first read of `_eigen` (_ld.py:106).
CallEigen(t, o) ==
  /\ Begin(t)
  /\ obj' = [obj EXCEPT ![t] = o]
  /\ Goto(t, IF eig[o] = NoEigen THEN "acquire" ELSE "ret")
  /\ how' = [how EXCEPT ![t] = "none"]
  /\ UNCHANGED <<res, told, objects, owner, gil, ghost>>

\* `ld.computed` (_ld.py:96-101): one unlocked read of `_eigen`.
CallComputed(t, o) ==
  /\ Begin(t)
  /\ obj' = [obj EXCEPT ![t] = o]
  /\ how' = [how EXCEPT ![t] = "told"]
  /\ res' = [res EXCEPT ![t] = eig[o]]
  /\ told' = [told EXCEPT ![t] = eig[o] # NoEigen]
  /\ heldAtRead' = [heldAtRead EXCEPT ![t] = owner[lockOf[o]] # NoThread]
  /\ UNCHANGED <<pc, objects, locks, nid, ran, failed, built>>

\* `copy.copy(ld)`, `copy.deepcopy(ld)` or a pickle round trip
\* (_ld.py:70-89): one read of the original's `__dict__` without its
\* lock, then a new object with a fresh lock.
CallCopy(t) ==
  /\ "copy" \in Kinds /\ ~made
  /\ Begin(t)
  /\ made' = TRUE
  /\ eig' = [eig EXCEPT !["copy"] = eig["orig"]]
  /\ lockOf' = [lockOf EXCEPT !["copy"] = 2]
  /\ how' = [how EXCEPT ![t] = "copied"]
  /\ UNCHANGED <<pc, obj, res, told, locks, ghost>>

\* `with self._eigen_lock` (_ld.py:107) blocks, without the GIL, until the
\* owner leaves its with-block.
Lock(t) == /\ pc[t] = "acquire"
           /\ owner[LockOf(t)] = NoThread
           /\ owner' = [owner EXCEPT ![LockOf(t)] = t]
           /\ Goto(t, "recheck")
           /\ UNCHANGED <<obj, left, mine, results, objects, gil, ghost>>

\* `if self._eigen is None` under the lock (_ld.py:108).
Recheck(t) == /\ pc[t] = "recheck" /\ Py(t)
              /\ Goto(t, IF eig[obj[t]] = NoEigen THEN "call" ELSE "exit")
              /\ UNCHANGED <<obj, left, mine, results, objects, locks, ghost>>

\* `np.asfortranarray` (_ld.py:109-111) and the call
\* `_core.eigen_symmetric` (112), whose argument pyo3 extracts with the GIL.
Call(t) == /\ pc[t] = "call"
           /\ TakeGil(t)
           /\ Goto(t, "detach")
           /\ UNCHANGED <<obj, left, mine, results, objects, owner, ghost>>

\* `py.detach` (bridge.rs:185) releases the GIL for the job.
Detach(t) == /\ pc[t] = "detach"
             /\ DropGil
             /\ Goto(t, "compute")
             /\ UNCHANGED <<obj, left, mine, results, objects, owner, ghost>>

\* The job (diag.rs:59-62) under `catch_unwind` (bridge.rs:187) makes the
\* object's next attempt, which fails when its number is in FailAt.
Compute(t) == /\ pc[t] = "compute"
              /\ nid' = nid + 1
              /\ mine' = [mine EXCEPT ![t] = nid + 1]
              /\ ran' = [ran EXCEPT ![obj[t]] = @ \cup {nid + 1}]
              /\ failed' = IF Cardinality(ran[obj[t]]) + 1 \in FailAt
                           THEN failed \cup {nid + 1} ELSE failed
              /\ Goto(t, "reattach")
              /\ UNCHANGED <<obj, left, results, objects, locks, built, heldAtRead>>

\* `detach` returns once it has the GIL back (bridge.rs:185), still under the lock.
Reattach(t) == /\ pc[t] = "reattach"
               /\ TakeGil(t)
               /\ Goto(t, "fill")
               /\ UNCHANGED <<obj, left, mine, results, objects, owner, ghost>>

\* The dict is built (`finish_outcome`, bridge.rs:212, with diag.rs:63-66),
\* the argument's borrow drops, and the call returns to Python, which may
\* then lose the GIL.
Fill(t) == /\ pc[t] = "fill"
           /\ DropGil
           /\ Goto(t, "status")
           /\ UNCHANGED <<obj, left, mine, results, objects, owner, ghost>>

\* `raise _error(outcome)` (_ld.py:113-114) leaves the with-block, whose
\* `__exit__` releases the lock. Otherwise `self._eigen = Eigen(...)` (446)
\* stores the Eigen once it is built.
Status(t) == /\ pc[t] = "status" /\ Py(t)
             /\ IF mine[t] \in failed
                THEN /\ Release(t)
                     /\ how' = [how EXCEPT ![t] = "raised"]
                     /\ Goto(t, "idle")
                     /\ UNCHANGED <<eig, built>>
                ELSE /\ eig' = [eig EXCEPT ![obj[t]] = mine[t]]
                     /\ built' = built \cup {mine[t]}
                     /\ Goto(t, "exit")
                     /\ UNCHANGED <<owner, how>>
             /\ UNCHANGED <<obj, left, mine, res, told, lockOf, made, gil, nid, ran, failed,
                            heldAtRead>>

\* The with-block ends, and `__exit__` releases the lock (_ld.py:107).
Exit(t) == /\ pc[t] = "exit" /\ Py(t)
           /\ Release(t)
           /\ Goto(t, "ret")
           /\ UNCHANGED <<obj, left, mine, results, objects, gil, ghost>>

\* `return self._eigen` (_ld.py:116), an unlocked read.
Ret(t) == /\ pc[t] = "ret" /\ Py(t)
          /\ res' = [res EXCEPT ![t] = eig[obj[t]]]
          /\ how' = [how EXCEPT ![t] = "returned"]
          /\ Goto(t, "idle")
          /\ UNCHANGED <<obj, left, mine, told, objects, locks, ghost>>

\* A thread's choice of its next call, which fairness does not cover.
Start(t) == \/ \E o \in Live : \/ CallEigen(t, o)
                               \/ "computed" \in Kinds /\ CallComputed(t, o)
            \/ CallCopy(t)

\* The steps of a call in progress, which fairness covers.
Fair(t) == \/ Lock(t) \/ Recheck(t) \/ Call(t) \/ Detach(t) \/ Compute(t)
           \/ Reattach(t) \/ Fill(t) \/ Status(t) \/ Exit(t) \/ Ret(t)

Terminated == \A t \in Threads : pc[t] = "idle" /\ left[t] = 0

\* Stutter at the end so that termination is not reported as a deadlock.
Done == Terminated /\ UNCHANGED vars

Next == (\E t \in Threads : Start(t) \/ Fair(t)) \/ Done

Spec == Init /\ [][Next]_vars /\ \A t \in Threads : WF_vars(Fair(t))

----
\* Properties.

TypeOK == /\ pc \in [Threads -> Pcs]
          /\ obj \in [Threads -> Objects]
          /\ left \in [Threads -> 0..Calls]
          /\ mine \in [Threads -> 0..MaxRuns]
          /\ how \in [Threads -> {"none", "returned", "raised", "told", "copied"}]
          /\ res \in [Threads -> Eigens]
          /\ told \in [Threads -> BOOLEAN]
          /\ eig \in [Objects -> Eigens]
          /\ lockOf \in [Objects -> Locks \cup {NoLock}]
          /\ made \in BOOLEAN
          /\ owner \in [Locks -> Threads \cup {NoThread}]
          /\ gil \in Threads \cup {NoThread}
          /\ nid \in 0..MaxRuns
          /\ (DOMAIN ran) = Objects /\ \A o \in Objects : ran[o] \subseteq Ids
          /\ failed \subseteq Ids
          /\ built \subseteq Ids
          /\ heldAtRead \in [Threads -> BOOLEAN]

\* Each lock is held by exactly the frame inside its with-block, so a call
\* that raises frees it, and no lock is held once every call has ended.
LockMatchesFrames == \A l \in Locks, t \in Threads :
                       owner[l] = t <=> pc[t] \in LockedPcs /\ LockOf(t) = l

\* With the GIL on, it is held by exactly the frame in C code that holds it.
GilMatchesFrames == \A t \in Threads : gil = t <=> UseGil /\ pc[t] \in GilPcs

\* No call waits for `_eigen_lock` while it holds the GIL, so a holder that
\* needs the GIL back never waits on its waiters.
NoGilWhileWaiting == \A t \in Threads : pc[t] = "acquire" => gil # t

\* The decomposition runs without the GIL, so other Python threads run meanwhile.
ComputesDetached == \A t \in Threads : pc[t] = "compute" => gil # t

\* Each LD object makes at most one attempt that does not fail.
AtMostOnce == \A o \in Objects : Cardinality(ran[o] \ failed) <= 1

\* Every `eigen` call that returns gives back the one Eigen its object holds, never None.
OneEigen == \A t \in Threads :
              how[t] = "returned" => res[t] # NoEigen /\ res[t] = eig[obj[t]]

\* The finished Eigen objects: the one the caller supplied, if any, and each
\* one built from an attempt that succeeded.
Finished == Supply \cup built

\* `_eigen` holds None, the supplied Eigen, or the finished Eigen of an attempt that succeeded.
Published == \A o \in Objects : eig[o] = NoEigen \/ eig[o] \in Finished

\* `computed` reports True only when `_eigen` already holds a finished Eigen.
ComputedMeansFinished == \A t \in Threads : how[t] = "told" /\ told[t] => res[t] \in Finished

\* `computed` reports True exactly when its read found an Eigen in `_eigen`.
ComputedTellsTruth == \A t \in Threads : how[t] = "told" => (told[t] <=> res[t] # NoEigen)

\* `computed` (_ld.py:96-101) takes no lock: while another thread holds an
\* object's `_eigen_lock`, a thread that can start a call can still read it.
\* On the standard build it may wait for the GIL, never for that lock.
ComputedNeverWaits == \A t \in Threads, o \in Live :
                        "computed" \in Kinds /\ CanBegin(t) /\ owner[lockOf[o]] # NoThread
                          => ENABLED CallComputed(t, o)

\* A call takes `_eigen_lock` only when its unlocked read found None
\* (_ld.py:106). Once `_eigen` holds an Eigen, computed or supplied,
\* `eigen` returns it without the lock.
FastPathUnlocked == [][\A t \in Threads : pc[t] = "idle" /\ pc'[t] = "acquire"
                                          => eig[obj'[t]] = NoEigen]_vars

\* An LD made with a decomposition, and its copy, hold that decomposition
\* and never compute one.
SuppliedUsedAsIs == Supplied => /\ \A o \in Live : eig[o] = Given
                                /\ nid = 0

\* A copy or pickle starts with the original's `_eigen`, the Eigen it held
\* or None (_ld.py:70-89).
CopyKeepsState == [][(~made /\ made') => eig'["copy"] = eig["orig"]]_vars

\* A call raises only for the failure of its own attempt, so a failure is
\* not cached: the next call makes a fresh attempt.
FailureNotCached == \A t \in Threads : how[t] = "raised" => mine[t] \in failed

\* The copy has a lock of its own, never the original's.
CopyOwnLock == made => lockOf["copy"] \in Locks /\ lockOf["copy"] # lockOf["orig"]

\* Every call that starts returns or raises.
CallsReturn == \A t \in Threads : pc[t] # "idle" ~> pc[t] = "idle"

----
\* Reachable states the properties depend on.

\* A call waits for the lock while its holder runs the job without the GIL.
WaiterBlocked == \E t, u \in Threads : /\ pc[t] = "acquire" /\ pc[u] = "compute"
                                       /\ owner[LockOf(t)] = u
\* A call that waited finds the Eigen stored, so the check under the lock matters.
LateWaiter == \E t \in Threads : pc[t] = "recheck" /\ eig[obj[t]] # NoEigen
\* `computed` reported False from a read made while another call held the object's lock.
ToldDuringRun == \E t \in Threads : how[t] = "told" /\ ~told[t] /\ heldAtRead[t]
\* `computed` reported True.
ToldComputed == \E t \in Threads : how[t] = "told" /\ told[t]
\* The copy holds an Eigen it never computed, so it came from the original.
CopyHoldsOriginals == made /\ eig["copy"] # NoEigen /\ ran["copy"] = {}
\* A call on the copy of a supplied LD returned the supplied Eigen.
CopyReturnsSupplied == \E t \in Threads : /\ how[t] = "returned" /\ obj[t] = "copy"
                                          /\ res[t] = Given
\* A call waits for the lock while its holder is about to raise.
WaiterBehindFailure == \E t, u \in Threads : /\ pc[t] = "acquire" /\ pc[u] = "status"
                                             /\ owner[LockOf(t)] = u /\ mine[u] \in failed
\* A later call has stored an Eigen after an attempt on the same object failed.
RetriedAfterFailure == \E o \in Objects : ran[o] \cap failed # {} /\ eig[o] # NoEigen
\* A lock holder waits to take the GIL back while another thread holds it.
HolderAwaitsGil == \E t \in Threads : pc[t] = "reattach" /\ gil \notin {NoThread, t}
\* The original and its copy run their jobs at once, each under its own lock.
BothComputing == \E t, u \in Threads : /\ pc[t] = "compute" /\ pc[u] = "compute"
                                       /\ obj[t] # obj[u]
====
