# exp35 — TEST CASES: does aliasing COUPLE modes (off-diagonal of L) or only FOLD eigenvalues?

**Question.** Generator `L = A − I` of a sampled linear modal system. At the aliasing collision
`f_s = f_1 + f_2` (two oscillators fold onto the same normalized frequency), does aliasing:
(a) introduce OFF-DIAGONAL coupling between the mode blocks of `L`, or (b) only FOLD the eigenvalues
(diagonal), leaving the frame intact? "measure eigenvector condition vs off-block mass."

**Setup (known ground truth).** Continuous modal generator = block-diag of 2×2 rotation-decay blocks
(modes f1=5 Hz, f2=15 Hz, small decay γ). Sample at rate `f_s` → discrete `A_modal = expm(L_c/f_s)`
(analytic per 2×2 block, pure numpy). Rotate into an observed frame by a fixed orthogonal `Q`:
`A_obs = Q A_modal Qᵀ`. Collision at `f_s = f1+f2 = 20` Hz (both modes alias to `f_s/4 = 5` Hz).

**Failure-informed design rules (from doc/failures + exp29/exp34 postmortems):**
- **R-tautology (exp29):** off-block of the TRUE operator in the TRUE frame is 0 for ANY `f_s` (A is
  block-diagonal in Q by construction). It MUST be measured only as a labelled tautology/control, never
  reported as the finding. The non-tautological measure is off-block of the DATA-ESTIMATED operator.
- **R-validate (exp21/exp30):** validate the DMD estimator on a KNOWN non-aliased system before trusting it.
- **R-null (F008):** always compare the collision against a NON-collision baseline + a noise band; never
  read a single setting in isolation.
- **R-degeneracy (exp34):** name the degeneracy explicitly (here: repeated eigenvalue at collision) and
  measure in a way that separates operator structure (semisimple vs defective) from estimation artifact.

## Test cases (script asserts each; PASS/FAIL printed)

| TC | What it checks | Input | Expected (PASS condition) | Guards |
|----|----------------|-------|---------------------------|--------|
| **TC0** | DMD estimator VALID on a known NON-aliased system (f_s=100≫2·f2) | noiseless trajectory | recovered mode freqs within 0.3 Hz of {5,15}; eigvec-matrix cond κ(V)≈1 (<5); off-block(Â, true frame)<1e-3 | exp21/30 estimator bug |
| **TC1** | TAUTOLOGY control: off-block of TRUE A in TRUE frame | sweep f_s 12..40 | off-block ≡ 0 (<1e-9) at EVERY f_s incl. collision | exp29 (label, don't report as finding) |
| **TC2** | Eigenvalue FOLDING | sweep f_s through 20 | recovered discrete freq of mode-2 folds toward mode-1; eigenvalue gap |λ1−λ2|→~0 at f_s=20 | — |
| **TC3** | SEMISIMPLE vs DEFECTIVE at collision | A at f_s=20 | nullity of (A−λI) = **2** (geometric mult = algebraic) ⇒ semisimple, NOT a Jordan block ⇒ no genuine coupling | (physics content) |
| **TC4** | EIGENVECTOR conditioning spikes at collision | sweep f_s, small noise | empirical eigenvector sensitivity (subspace-angle move under ε) and 1/gap PEAK at f_s=20; baseline low off-collision | — |
| **TC5** | DEFECTIVE CONTRAST: what real coupling looks like | known Jordan block | nullity(A−λI)=**1** (defective) AND off-block that NO orthogonal frame removes (non-normality>0) — distinct from TC3 | exp29 (define "coupling") |
| **TC6** | NON-tautological coupling: off-block of ESTIMATED A (DMD+noise) in TRUE frame | sweep f_s, noise σ | off-block ≈0 off-collision, RISES at f_s=20 (noise-driven rotation inside the degenerate eigenspace); frame-recovery MCC drops at collision | exp29 |
| **TC7** | NULL/variance control | non-collision f_s across seeds | estimated off-block stays in a low band (so TC6's collision rise is real, not generic noise) | F008 |

## Pre-registered predictions (falsifiable — report honestly if refuted)
- **P1** off-block(true, true frame) ≡ 0 always (tautology; TC1).
- **P2** at collision the discrete eigenvalues COINCIDE (fold) but A stays SEMISIMPLE (TC2+TC3): aliasing
  does NOT create a defective/Jordan coupling.
- **P3** eigenvector conditioning (≈1/gap) DIVERGES at collision — this is the real signature (TC4).
- **P4** apparent coupling (estimated off-block) appears ONLY at collision and ONLY under noise = an
  ESTIMATION artifact of the degenerate eigenspace, not operator coupling (TC6 vs TC7).
- **P5** a genuinely defective system (TC5) shows nullity 1 + irremovable off-block — the contrast proving
  aliasing (TC3) is a different thing.

## Expected answer (to be confirmed/refuted by the run)
Aliasing **only folds eigenvalues**; it does **not** couple modes (the true generator stays block-diagonal
in the modal frame — a semisimple repeated eigenvalue at collision, not a Jordan block). The operational
consequence is **eigenvector ill-conditioning** (the degenerate eigenspace makes eigenvectors non-unique),
which shows up as **apparent** off-block coupling **only** when the operator/frame is estimated from noisy
sampled data. So: eigenvector condition → ∞ at collision; true off-block ≡ 0 (tautology); estimated
off-block rises at collision (artifact). This corrects exp29 (whose off-block=0 was tautological) and adds
the semisimple-vs-defective distinction + the estimated-frame artifact as the real content.

## RESULTS (post-run, honest — 2026-07-11)
**8/8 test cases PASS** after two of my own measurement bugs were caught by the harness and fixed:
(1) an `eig_gap` that conflated the two-mode f1+f2 collision with the single-mode-at-Nyquist degeneracy at
f_s=30 (fixed → analytic `mode_dist` + swept f_s∈{40,26,23,21,20}); (2) an eigenvector-tracking bug
(`argmax(imag)` swapping modes under noise → spurious 30° at a non-collision). Both were the same failure
class the design is meant to guard against — the dynamic tests caught them.

**P3 was REFUTED and is reported as such:** I predicted the eigenvector condition number κ(V) diverges at
collision. It does NOT — κ(V) stays O(1) (true ~1.00 normal; estimated ~2.5). Reason: the collision is
**semisimple** (TC3, nullity 2), not defective, so eigenvectors remain choosable near-orthonormal. κ(V)
WOULD diverge for a genuine Jordan coupling (TC5, κ≈1e16) — that contrast is the point. So the answer to
"eigenvector condition vs off-block mass": **both the true off-block (≡0, tautology) and κ(V) (~O(1)) are
FLAT**; the ONLY discriminating quantity is the **estimated off-block** (TC6: 0.002→0.30 at collision,
noise-driven frame rotation in the degenerate eigenspace) — an identifiability/estimation effect, not
operator coupling. Verdict: aliasing FOLDS eigenvalues + destroys data-identifiability of the mode frame;
it does NOT couple the modes.
