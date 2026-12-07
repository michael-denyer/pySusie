------------------------------ MODULE IBSSInputs ------------------------------
(***************************************************************************)
(* Exploration inputs for IBSSLoop: small abstract domains that TLC        *)
(* enumerates completely. formal/vectors/check_ibss.py replaces this       *)
(* module with one built from formal/vectors/ibss_control.json.            *)
(*                                                                         *)
(* ELBO values are small integers compared with an integer Tol. 99 stands  *)
(* for NA, NaN or +-Inf: any diff that touches it is "fail". The initial   *)
(* prev_elbo is -Inf (susie_workhorse.R:74), which only iteration 1 sees,  *)
(* and iteration 1 is never checked.                                       *)
(*                                                                         *)
(* Alpha values are tokens. A history entry is within tol of the current  *)
(* alpha when the two tokens are equal or their pair is in CloseRel, which *)
(* need not be transitive. (TLC configuration files cannot hold tuples, so *)
(* pairs are two-element sets.) Here closeness depends on the alphas only; *)
(* in R it also depends on the V each history PIP was stored under, which  *)
(* the replay reads from R's own diffs.                                    *)
(* Every cycle average is the one token "avg", close only to itself.       *)
(***************************************************************************)
EXTENDS Integers, Sequences

CONSTANTS MaxIter, Method, Window, Tol, ElboVals, Tokens, CloseRel, LamVals

NonFinite == 99
NegInf == -99

Cases == {"explore"}
MaxIterOf(case) == MaxIter
MethodOf(case) == Method
WindowOf(case) == Window

InitAlpha(case) == "t0"
InitElbo == NegInf
TokenSet(case) == Tokens \cup {"t0", "avg"}

ElboChoices(case, i) == ElboVals
AlphaChoices(case, i) == Tokens
LamChoices(case, i) == LamVals

DiffClass(case, e, prev) ==
  IF e \in {NonFinite, NegInf} \/ prev \in {NonFinite, NegInf} THEN "fail"
  ELSE IF e - prev < -Tol THEN "dec"
  ELSE IF e - prev >= 0 /\ e - prev < Tol THEN "conv"
  ELSE "other"

Near(a, b) == a = b \/ {a, b} \in CloseRel
CloseLag(case, i, cur, h, k) == Near(cur, h[Len(h) - k + 1])

AvgToken(case, i, ms) == "avg"
=============================================================================
