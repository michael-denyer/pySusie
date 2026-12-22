------------------------------- MODULE IBSSLoop -------------------------------
(***************************************************************************)
(* The IBSS outer loop of susieR 2.0.0 (commit 4134b03), as control flow.  *)
(*                                                                         *)
(* Follows:                                                                *)
(*   R/susie_workhorse.R:64-117     the fixed-L loop, its ordering and the *)
(*                                  non-convergence message and warning    *)
(*   R/model_methods.R:196-300      check_convergence.default              *)
(*   R/susie_utils.R:298-363        check_alpha_pip_cycle_convergence      *)
(*   R/susie_utils.R:52-61          warning_message (one message each)     *)
(* It describes drive_ibss_loop and ModeStepper's sweep (fit/ibss.rs),     *)
(* PlainMode's kept products (fit/ibss/plain.rs) and check_convergence     *)
(* (fit/converge.rs). The Rust test replays the ibss_control.json vectors  *)
(* through that same outer driver.                                         *)
(*                                                                         *)
(* One iteration is four steps, as in the source:                          *)
(*   Fit        ibss_fit                   susie_workhorse.R:84            *)
(*   Objective  get_objective              susie_workhorse.R:87            *)
(*   Check      check_convergence, then    susie_workhorse.R:88-96         *)
(*              prev_elbo and prev_alpha                                   *)
(*   Variance   update_model_variance      susie_workhorse.R:101           *)
(* Check runs before Variance and the loop breaks between them, so the     *)
(* converged iteration never refreshes sigma2.                             *)
(*                                                                         *)
(* Arithmetic is not modelled. The module IBSSInputs supplies it:          *)
(*   ElboChoices/AlphaChoices/LamChoices  what one iteration may produce   *)
(*   DiffClass(c, e, prev)  how elbo - prev_elbo compares with tol:        *)
(*     "fail" (NA or infinite), "dec" (< -tol), "conv" ([0, tol)),         *)
(*     "other" (anything else)                                             *)
(*   CloseLag(c, i, cur, h, k)  at the check of iteration i, the current *)
(*     alpha cur is within tol of the history entry k lags back in h: the  *)
(*     max of max|alpha - alpha_h| and max|PIP - PIP_h|, where PIP_h is the *)
(*     PIP R stored with that entry, under the prior variances V of the    *)
(*     iteration that stored it (susie_utils.R:319-327, 354-355)           *)
(*   AvgToken(c, i, ms)  the alpha that averages the tokens ms at iter i   *)
(* formal/tla/IBSSInputs.tla explores small abstract domains.              *)
(* formal/vectors/check_ibss.py replaces it with one built from            *)
(* formal/vectors/ibss_control.json, whose arithmetic R computed, and      *)
(* checks that this loop then reproduces every R outcome.                  *)
(*                                                                         *)
(* NaN inputs. IBSSInputs has none, so this module adds them for           *)
(* exploration only. The alpha token "nan" holds a NaN; with it in         *)
(* TokenSet(c), each iteration's lambda_bias_diff may also be NaN          *)
(* (NaNInputs). The replay's tokens are always a0..an, avg@i and           *)
(* wrong-average, so neither occurs there. A NaN stops the loop with R's   *)
(* "missing value where TRUE/FALSE needed" (pc = "stopped"):               *)
(*   - a NaN state diff at a lag the scan reaches, in R's `if (lag_diff <  *)
(*     tol)` (susie_utils.R:334, 340) and the r_lt that the port's         *)
(*     alpha_pip_cycle calls;                                              *)
(*   - a NaN lambda_bias_diff on a check that would converge, in R's       *)
(*     `isTRUE(model$converged) && lambda_diff > params$tol`               *)
(*     (model_methods.R:250, 286) and the port's apply_lambda_guard. On a  *)
(*     check that does not converge, FALSE && NA is FALSE and the loop     *)
(*     goes on.                                                            *)
(* Any message the check emitted before comes first. A NaN alpha stops at  *)
(* lag 1, since a check that completes never stores one in the history.    *)
(*                                                                         *)
(* What the variance update reads. R's update_model_variance reads         *)
(* get_ER2 of model$alpha, averaged or not, with the fitted values         *)
(* model$Xr that ibss_fit left, which no average touches. PlainMode keeps  *)
(* each effect's product of its last update (`kept`), and its objective    *)
(* returns er2 as ObjState, which drive_ibss_loop passes to the variance   *)
(* update. Both belong to the alpha before an average. settle_average,     *)
(* which PlainMode::update_variance calls, drops products and recomputes   *)
(* er2 after averaging. The ghosts fitted, kept and er2 record which alpha *)
(* each read follows. They keep one product for all effects; the port      *)
(* keeps one per effect, and none for data that keeps no products          *)
(* (KEEPS_PRODUCTS is false for MixtureSs, fit/panels/methods.rs) or under *)
(* SuSiE-inf (fit/inf.rs), where InfMode::update_variance ignores the      *)
(* flag. SuSiE-ash runs inside PlainMode, so it calls settle_average via   *)
(* the same path.                                                          *)
(*                                                                         *)
(* Assumptions: params$L_greedy is NULL (the greedy outer loop, lines      *)
(* 21-62, is out of scope), no SuSiE-ash pass, refine = FALSE, verbose =   *)
(* FALSE, max_iter >= 1. lambda_bias_diff > tol is an input per iteration  *)
(* (LamChoices); it is FALSE on every path but R_finite and R_mismatch.    *)
(*                                                                         *)
(* Inputs only R takes. The port fixes the cycle window at 5               *)
(* (CYCLE_WINDOW, fit/converge.rs) and susie() never sets pip_stall_window *)
(* (susie_utils.R:300-304), so a Window other than 5 describes R alone. A  *)
(* fractional max_iter runs its truncated count of iterations (seq_len,    *)
(* susie_workhorse.R:79; `max_iter as usize` in drive_ibss_loop), but both *)
(* sides print it as given in the non-convergence message and warning      *)
(* (susie_workhorse.R:114; not_converged in fit/ibss.rs). MaxIter is the   *)
(* truncated count, and Msg carries it in place of the printed value.      *)
(*                                                                         *)
(* An infinite objective: get_objective.default stops on one               *)
(* (model_methods.R:364-366), as the port's elbo::finite does, called by   *)
(* objective_with_slots. The model leaves that stop out. DiffClass "fail"  *)
(* still occurs in the shipped loop, from a NaN objective, which both      *)
(* sides pass on, or from the difference of two finite ones that           *)
(* overflows. The vectors elbo-inf-iter2 and elbo-minus-inf-iter1 script   *)
(* +-Inf through get_objective.scripted (gen_ibss_control.R), past that    *)
(* stop, so the replay needs +-Inf to give "fail"; the replay's inputs     *)
(* cannot tell it from NaN.                                                *)
(*                                                                         *)
(* Other errors are left out, because the loop adds no control flow to     *)
(* them: each ends the call at once, R's by stop() and the port's by `?`.  *)
(* Fit stands for all of ibss_fit                                          *)
(* (iterative_bayesian_stepwise_selection.R:203-269): the effect updates,  *)
(* the slot activity updates, fit_R_mismatch and validate_prior, which the *)
(* port runs in ModeStepper::sweep as slot.skips, update_effect,           *)
(* adjust_fitted_for_c_hat, slot.end_of_sweep, mismatch.end_of_sweep and   *)
(* validate_prior. The same holds for the errors of update_variance        *)
(* (ModeStepper::after_non_converged) and after_sweeps                     *)
(* (ModeStepper::after_loop).                                              *)
(*                                                                         *)
(* The lambda_infl_changed reason. R sets it on the whole PIP branch       *)
(* (model_methods.R:236-255), so also on an ELBO-method check whose ELBO   *)
(* diff is NA or infinite; the port sets it only under convergence_method  *)
(* pip (apply_lambda_guard). The model follows R. No shipped caller        *)
(* reaches the difference: lambda_bias_diff exists only with R_finite or   *)
(* R_mismatch, and with either the constructors force pip                  *)
(* (susie_constructors.R:955-961; single_panel in data/rss.rs and, for a   *)
(* list of panels, assemble_mixture_data in fit/panels/constructor.rs).    *)
(* The vector elbo-stale-reason, method elbo with a lambda diff, is a      *)
(* state no constructor produces.                                          *)
(*                                                                         *)
(* Alpha and the PIP are never empty. With no effects or no variables,     *)
(* state_diff also raises R's warning "no non-missing arguments to max;    *)
(* returning -Inf", which MessageRule does not cover. The R_mismatch       *)
(* cold-start update (initialize_mismatch) and the max_iter < 1 stop after *)
(* it (drive_ibss_loop) come before iteration 1 and are not modelled.      *)
(*                                                                         *)
(* Source read at a02711d2ef519e1253ede3f12d94f54e192de110.                *)
(***************************************************************************)
EXTENDS Integers, Sequences, FiniteSets, IBSSInputs

VARIABLES
  c,          \* which input case this behaviour follows
  pc,         \* "fit", "objective", "check", "variance", "finish", "done", "stopped"
  iter,       \* the loop counter of susie_workhorse.R:79
  alpha,      \* model$alpha
  lam,        \* this iteration's lambda_bias_diff > tol
  lamNaN,     \* this iteration's lambda_bias_diff is NaN
  elbo,       \* elbo[iter + 1]
  prevElbo,   \* model$runtime$prev_elbo
  prevAlpha,  \* model$runtime$prev_alpha
  hist,       \* model$runtime$alpha_history; <<>> while it is NULL
  converged,  \* model$converged
  reason,     \* model$convergence_reason
  updates,    \* how many times update_model_variance has run
  msgs,       \* messages and warnings, in order
  fitted,     \* the alpha whose products the fitted values hold
  kept,       \* the alpha whose products PlainMode keeps, or NoProducts
  er2,        \* the get_ER2 PlainMode holds: of which alpha, with which fitted values
  trace       \* one record per step, for the properties and the R replay

reads == <<fitted, kept, er2>>
vars == <<c, pc, iter, alpha, lam, lamNaN, elbo, prevElbo, prevAlpha, hist, converged, reason,
          updates, msgs, reads, trace>>

MinOf(S) == CHOOSE x \in S : \A y \in S : x <= y
Last(s) == s[Len(s)]

NoReason == [kind |-> "none", lag |-> 0]
Msg(kind, i) == [kind |-> kind, iter |-> i]
NoRead == [prod |-> "", fit |-> ""]
Blank == [ev |-> "", iter |-> 0, sig |-> 0, tok |-> "", conv |-> FALSE, reason |-> NoReason,
          hist |-> <<>>, pip |-> FALSE, d |-> "", lag |-> 0, avg |-> FALSE, cur |-> "",
          h0 |-> <<>>, e |-> 0, lam |-> FALSE, lamNaN |-> FALSE, why |-> "", prod |-> "",
          er2 |-> NoRead]

CaseMaxIter == MaxIterOf(c)
CaseWindow == WindowOf(c)
CaseMethod == MethodOf(c)

NaNToken == "nan"
IsNaN(a) == a = NaNToken
NaNInputs == NaNToken \in TokenSet(c)
NoProducts == "none"
\* The alpha whose products a sweep or get_ER2 multiplies: the kept one, else model$alpha's.
ProductsOf(k) == IF k = NoProducts THEN alpha ELSE k
ER2Of(k) == [prod |-> ProductsOf(k), fit |-> fitted]

-----------------------------------------------------------------------------
(* check_alpha_pip_cycle_convergence, R/susie_utils.R:316-361. h0 is the   *)
(* history it starts from: the stored one, or prev_alpha the first time.   *)
H0 == IF hist = <<>> THEN <<prevAlpha>> ELSE hist
CloseAtLag(h, k) == CloseLag(c, iter, alpha, h, k)
\* 0: no convergence; 1: fixed point; k >= 2: the shortest lag that closes a cycle.
FoundLag(h) ==
  IF CloseAtLag(h, 1) THEN 1
  ELSE LET lags == {k \in 2..MinOf({CaseWindow, Len(h)}) : CloseAtLag(h, k)}
       IN IF lags = {} THEN 0 ELSE MinOf(lags)
Members(h, k) == SubSeq(h, Len(h) - k + 2, Len(h)) \o <<alpha>>
Trim(h) == IF Len(h) > CaseWindow THEN SubSeq(h, Len(h) - CaseWindow + 1, Len(h)) ELSE h
\* The scan compares lag 1, then lags 2 to the window in order, and stops at the first that
\* closes. It meets a NaN diff when one involves a NaN alpha and no earlier lag closed.
MeetsNaN(i, cur, h) ==
  \E k \in 1..MinOf({CaseWindow, Len(h)}) :
    /\ IsNaN(cur) \/ IsNaN(h[Len(h) - k + 1])
    /\ \A j \in 1..(k - 1) : ~CloseLag(c, i, cur, h, j)

-----------------------------------------------------------------------------
Init ==
  /\ c \in Cases
  /\ pc = "fit"
  /\ iter = 0
  /\ alpha = InitAlpha(c)
  /\ lam = FALSE
  /\ lamNaN = FALSE
  /\ elbo = InitElbo
  /\ prevElbo = InitElbo
  /\ prevAlpha = InitAlpha(c)
  /\ hist = <<>>
  /\ converged = FALSE
  /\ reason = NoReason
  /\ updates = 0
  /\ msgs = <<>>
  /\ fitted = InitAlpha(c)
  /\ kept = InitAlpha(c)
  /\ er2 = [prod |-> InitAlpha(c), fit |-> InitAlpha(c)]
  /\ trace = <<>>

\* The sweep reads each effect's kept product, or multiplies model$alpha's, then keeps the new
\* products (PlainMode::update_effect); the fitted values are those of the new alpha.
Fit ==
  /\ pc = "fit"
  /\ \E a \in AlphaChoices(c, iter + 1), l \in LamChoices(c, iter + 1) :
       /\ alpha' = a
       /\ lam' = l
  /\ lamNaN' \in IF NaNInputs /\ ~lam' THEN BOOLEAN ELSE {FALSE}
  /\ fitted' = alpha'
  /\ kept' = alpha'
  /\ iter' = iter + 1
  /\ trace' = Append(trace, [Blank EXCEPT !.ev = "fit", !.iter = iter + 1, !.sig = updates,
                                          !.tok = alpha, !.prod = ProductsOf(kept)])
  /\ pc' = "objective"
  /\ UNCHANGED <<c, elbo, prevElbo, prevAlpha, hist, converged, reason, updates, msgs, er2>>

\* PlainMode::objective computes get_ER2 from the kept products.
Objective ==
  /\ pc = "objective"
  /\ elbo' \in ElboChoices(c, iter)
  /\ er2' = ER2Of(kept)
  /\ trace' = Append(trace, [Blank EXCEPT !.ev = "objective", !.iter = iter])
  /\ pc' = "check"
  /\ UNCHANGED <<c, iter, alpha, lam, lamNaN, prevElbo, prevAlpha, hist, converged, reason,
                 updates, msgs, fitted, kept>>

\* check_convergence.default, R/model_methods.R:211-300, followed by
\* susie_workhorse.R:91-96. A NaN stops it after its messages.
Check ==
  /\ pc = "check"
  /\ LET d == DiffClass(c, elbo, prevElbo)
         usePip == iter > 1 /\ (CaseMethod = "pip" \/ d = "fail")
         lag == IF usePip THEN FoundLag(H0) ELSE 0
         avg == usePip /\ lag >= 2
         alpha1 == IF avg THEN AvgToken(c, iter, Members(H0, lag)) ELSE alpha
         hist1 == IF usePip THEN Trim(Append(H0, alpha1)) ELSE hist
         raw == IF iter = 1 THEN FALSE
                ELSE IF usePip THEN lag >= 1 ELSE d = "conv"
         conv == raw /\ ~lam
         reason1 == IF iter = 1 \/ ~usePip THEN reason
                    ELSE IF raw /\ lam THEN [kind |-> "lambda", lag |-> 0]
                    ELSE IF lag = 1 THEN [kind |-> "fixed", lag |-> 1]
                    ELSE IF lag >= 2 THEN [kind |-> "cycle", lag |-> lag]
                    ELSE NoReason
         new == (IF iter > 1 /\ d = "fail" /\ CaseMethod = "elbo"
                 THEN <<Msg("nonfinite", iter)>> ELSE <<>>)
                \o (IF iter > 1 /\ ~usePip /\ d = "dec" THEN <<Msg("decrease", iter)>> ELSE <<>>)
         stop == IF usePip /\ MeetsNaN(iter, alpha, H0) THEN "nan-diff"
                 ELSE IF raw /\ lamNaN THEN "nan-lambda"
                 ELSE ""
         seen == [Blank EXCEPT !.iter = iter, !.pip = usePip, !.d = d, !.lag = lag, !.avg = avg,
                               !.cur = alpha, !.h0 = H0, !.e = elbo, !.lam = lam,
                               !.lamNaN = lamNaN]
     IN /\ msgs' = msgs \o new
        /\ IF stop = ""
           THEN /\ alpha' = alpha1
                /\ hist' = hist1
                /\ converged' = conv
                /\ reason' = reason1
                /\ prevElbo' = elbo
                /\ prevAlpha' = alpha1
                /\ trace' = Append(trace, [seen EXCEPT !.ev = "check", !.conv = conv,
                                                       !.reason = reason1, !.hist = hist1,
                                                       !.tok = alpha1])
                /\ pc' = IF conv THEN "finish" ELSE "variance"
           ELSE /\ trace' = Append(trace, [seen EXCEPT !.ev = "stop", !.why = stop])
                /\ pc' = "stopped"
                /\ UNCHANGED <<alpha, hist, converged, reason, prevElbo, prevAlpha>>
  /\ UNCHANGED <<c, iter, lam, lamNaN, elbo, updates, reads>>

\* update_model_variance. PlainMode::update_variance receives the objective's er2 through
\* ObjState. If the check averaged a cycle, settle_average drops the kept products and recomputes
\* er2 from model$alpha.
Variance ==
  /\ pc = "variance"
  /\ updates' = updates + 1
  /\ LET avgd == Last(trace).avg
     IN /\ kept' = IF avgd THEN NoProducts ELSE kept
        /\ er2' = IF avgd THEN ER2Of(kept') ELSE er2
  /\ trace' = Append(trace, [Blank EXCEPT !.ev = "variance", !.iter = iter, !.er2 = er2'])
  /\ pc' = IF iter = CaseMaxIter THEN "finish" ELSE "fit"
  /\ UNCHANGED <<c, iter, alpha, lam, lamNaN, elbo, prevElbo, prevAlpha, hist, converged,
                 reason, msgs, fitted>>

\* susie_workhorse.R:113-117: warning_message() then warning(), when not converged.
Finish ==
  /\ pc = "finish"
  /\ msgs' = IF converged THEN msgs
             ELSE msgs \o <<Msg("noconv_message", CaseMaxIter),
                            Msg("noconv_warning", CaseMaxIter)>>
  /\ pc' = "done"
  /\ UNCHANGED <<c, iter, alpha, lam, lamNaN, elbo, prevElbo, prevAlpha, hist, converged,
                 reason, updates, reads, trace>>

\* The loop has returned, or stopped with an error.
Done == pc \in {"done", "stopped"} /\ UNCHANGED vars

Next == Fit \/ Objective \/ Check \/ Variance \/ Finish \/ Done

Spec == Init /\ [][Next]_vars /\ WF_vars(Next)

-----------------------------------------------------------------------------
(* Properties.                                                             *)

TypeOK ==
  /\ pc \in {"fit", "objective", "check", "variance", "finish", "done", "stopped"}
  /\ iter \in 0..CaseMaxIter
  /\ alpha \in TokenSet(c) /\ prevAlpha \in TokenSet(c)
  /\ lam \in BOOLEAN /\ lamNaN \in BOOLEAN /\ converged \in BOOLEAN
  /\ hist \in Seq(TokenSet(c))
  /\ updates \in 0..CaseMaxIter
  /\ fitted \in TokenSet(c) /\ kept \in TokenSet(c) \cup {NoProducts}
  /\ er2 \in [prod : TokenSet(c), fit : TokenSet(c)]

Events(kind) == {k \in 1..Len(trace) : trace[k].ev = kind}
Checks == {trace[k] : k \in Events("check")}

\* The loop stops by max_iter: never more than max_iter iterations, and it
\* reaches "done" (Termination, under weak fairness on Next).
IterBound == iter <= CaseMaxIter
Termination == <>(pc = "done")

\* Each iteration is fit, objective, check, then variance unless that check
\* converged, and nothing follows a converged check.
StepOrder ==
  \A k \in 1..Len(trace) :
    LET e == trace[k] IN
    /\ e.ev = "fit" => /\ k = 1 \/ trace[k - 1].ev = "variance"
                       /\ e.iter = Cardinality({j \in 1..k : trace[j].ev = "fit"})
    /\ e.ev = "objective" => trace[k - 1].ev = "fit" /\ trace[k - 1].iter = e.iter
    /\ e.ev = "check" => trace[k - 1].ev = "objective" /\ trace[k - 1].iter = e.iter
    /\ e.ev = "variance" => trace[k - 1].ev = "check" /\ trace[k - 1].iter = e.iter
                            /\ ~trace[k - 1].conv
    /\ (e.ev = "check" /\ e.conv) => k = Len(trace)

\* sigma2 is refreshed after every iteration except a converged one: the fit
\* of iteration i sees i - 1 updates, and the final count is
\* niter - [converged].
VarianceCount ==
  /\ \A k \in Events("fit") : trace[k].sig = trace[k].iter - 1
  /\ pc = "done" => updates = iter - (IF converged THEN 1 ELSE 0)

\* Iteration 1 is never checked, so it never converges.
NoConvergenceAtIter1 == \A e \in Checks : e.iter = 1 => ~e.conv /\ ~e.pip

\* The ELBO rule converges only on 0 <= diff < tol with no pending lambda change.
ElboRule == \A e \in Checks : (e.conv /\ ~e.pip) => e.d = "conv" /\ ~e.lam

\* And it converges on every such diff after iteration 1 (check_convergence,
\* model_methods.R:280-287).
ElboConverse == \A e \in Checks : (e.iter > 1 /\ ~e.pip /\ e.d = "conv" /\ ~e.lam) => e.conv

\* The PIP rule converges only on a fixed point or a cycle with no pending
\* lambda change (model_methods.R:243-255), ...
PipRule == \A e \in Checks : (e.pip /\ e.conv) => e.lag >= 1 /\ ~e.lam

\* ... and on every one (alpha_pip_cycle, apply_lambda_guard).
PipConverse == \A e \in Checks : (e.pip /\ e.lag >= 1 /\ ~e.lam) => e.conv

\* Each diff is taken against the previous iteration's ELBO, a non-finite one
\* included, so an NA or infinite ELBO at iteration k sends iteration k + 1
\* down the PIP path as well.
PrevElboIsLastElbo ==
  \A k1, k2 \in Events("check") :
    trace[k2].iter = trace[k1].iter + 1 => trace[k2].d = DiffClass(c, trace[k2].e, trace[k1].e)

\* Cycle averaging happens only on the PIP path, at a lag of 2 or more within
\* the window and the history, when lag 1 is not close, the chosen lag is,
\* and no shorter lag is. The new alpha averages the last lag - 1 history
\* entries and the current alpha.
AveragingOnlyOnCycle ==
  \A e \in Checks :
    e.avg =>
      /\ e.pip /\ e.lag >= 2 /\ e.lag <= CaseWindow /\ e.lag <= Len(e.h0)
      /\ ~CloseLag(c, e.iter, e.cur, e.h0, 1)
      /\ CloseLag(c, e.iter, e.cur, e.h0, e.lag)
      /\ \A j \in 2..(e.lag - 1) : ~CloseLag(c, e.iter, e.cur, e.h0, j)
      /\ e.tok = AvgToken(c, e.iter, SubSeq(e.h0, Len(e.h0) - e.lag + 2, Len(e.h0)) \o <<e.cur>>)

\* The history grows only on PIP-path checks: it is NULL until the first
\* one, then holds prev_alpha plus one entry per PIP-path check, up to the
\* window. ELBO-path iterations leave it stale.
HistoryGrowth ==
  LET n == Cardinality({k \in Events("check") : trace[k].pip})
  IN Len(hist) = IF n = 0 THEN 0 ELSE MinOf({CaseWindow, n + 1})

\* The variance update reads get_ER2 of the alpha the check left, averaged
\* or not, with the fitted values of the fit's alpha, which no average
\* touches: R's model$alpha and model$Xr (susie_workhorse.R:101).
VarianceReadsCheckedAlpha ==
  \A k \in Events("variance") :
    trace[k].er2 = [prod |-> trace[k - 1].tok, fit |-> trace[k - 1].cur]

\* Each sweep reads the products of the alpha it starts from, as R's
\* compute_residuals does with model$alpha, an average included.
SweepReadsCurrentAlpha == \A k \in Events("fit") : trace[k].prod = trace[k].tok

\* The two ELBO messages fire exactly when the source says.
MessageRule ==
  \A e \in Checks :
    /\ (Msg("nonfinite", e.iter) \in {msgs[k] : k \in 1..Len(msgs)})
         <=> (e.iter > 1 /\ e.d = "fail" /\ CaseMethod = "elbo")
    /\ (Msg("decrease", e.iter) \in {msgs[k] : k \in 1..Len(msgs)})
         <=> (e.iter > 1 /\ ~e.pip /\ e.d = "dec")

\* The non-convergence message and warning come last, exactly when the fit
\* did not converge, and only after max_iter iterations.
WarningRule ==
  pc = "done" =>
    /\ (~converged) <=> (Len(msgs) >= 2 /\ msgs[Len(msgs)] = Msg("noconv_warning", CaseMaxIter))
    /\ ~converged => iter = CaseMaxIter
    /\ \A k \in 1..Len(msgs) : msgs[k].kind \in {"noconv_message", "noconv_warning"}
                                 => k >= Len(msgs) - 1

\* A check is in error when its scan meets a NaN diff, or its lambda_bias_diff is NaN and it
\* would converge. No check completes in error, the loop stops exactly at one, after its
\* objective and its non-finite message, and nothing runs after the stop.
WouldConverge(e) == e.iter > 1 /\ IF e.pip THEN e.lag >= 1 ELSE e.d = "conv"
InError(e) == (e.pip /\ MeetsNaN(e.iter, e.cur, e.h0)) \/ (e.lamNaN /\ WouldConverge(e))
NaNStops ==
  /\ \A e \in Checks : ~InError(e)
  /\ \A k \in Events("stop") :
       /\ InError(trace[k])
       /\ k = Len(trace) /\ pc = "stopped"
       /\ trace[k - 1].ev = "objective" /\ trace[k - 1].iter = trace[k].iter
       /\ (Msg("nonfinite", trace[k].iter) \in {msgs[j] : j \in 1..Len(msgs)})
            <=> (trace[k].d = "fail" /\ CaseMethod = "elbo")
  /\ pc = "stopped" => Events("stop") # {}

\* With NaN inputs the loop returns or stops (under weak fairness on Next).
TerminationOrStop == <>(pc \in {"done", "stopped"})

-----------------------------------------------------------------------------
(* States the matrix's reach checks require.                               *)
CycleAveraged(k) == \E e \in Checks : e.avg /\ e.lag = k
Cycle2Averaged == CycleAveraged(2)
Cycle5Averaged == CycleAveraged(5)
StaleHistoryCompared ==
  \E k1, k2 \in Events("check") :
    k1 < k2 /\ trace[k1].pip /\ trace[k2].pip /\ trace[k2].iter > trace[k1].iter + 1
LambdaKeptAverage == \E e \in Checks : e.avg /\ ~e.conv
ElboDecreaseWarned == \E k \in 1..Len(msgs) : msgs[k].kind = "decrease"
EndedUnconverged == pc = "done" /\ ~converged
ConvergedAtMaxIter == pc = "done" /\ converged /\ iter = CaseMaxIter
Stops == {trace[k] : k \in Events("stop")}
StoppedOnNaNDiff == \E s \in Stops : s.why = "nan-diff"
StoppedOnNaNLambda == \E s \in Stops : s.why = "nan-lambda"
NaNLambdaPassed == \E e \in Checks : e.lamNaN /\ e.iter > 1
NaNAlphaOnElboPath == \E e \in Checks : ~e.pip /\ e.iter > 1 /\ IsNaN(e.cur)
=============================================================================
