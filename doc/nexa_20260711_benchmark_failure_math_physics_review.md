# Nexa 2026-07-11 Benchmark Failure Review

Date: 2026-07-11  
Project read: `E:\personal_project_2.o\baby_ai`  
Benchmark reviewed: `scripts\run_record_corpus.ps1 b c d e g p t v z`  
Observed result: first-pass accuracy `4/63 = 6.3%`

## 1. Executive conclusion

This benchmark is not evidence that Nexa "cannot hear" the new letters. It is primarily evidence that the run used a vowel-only recognizer to score mostly untrained consonant letter names.

The benchmark output itself says:

```text
Enrolled: A E I O U
```

Then it prompts:

```text
B C D E G P T V Z
```

For B, C, D, G, P, T, V, and Z, there are no enrolled B/C/D/G/P/T/V/Z templates in the decision set. With the current closed-set nearest-template rule, the recognizer must choose one of `A E I O U` whenever the best vowel distance is below the reject threshold. That is exactly what happened.

The true failure is therefore:

1. The run mixed two jobs: corpus capture for future V2 data and recognition accuracy scoring.
2. The recognizer was asked to classify out-of-vocabulary letters in a closed vocabulary.
3. The current vowel-tuned MFCC+DTW representation collapses many `/i:/` letter names toward E because their long vowel nucleus is E-like and their consonant cue is short.
4. The reject gate is not an OOV detector; it is only a "too far from every known template" guard. Most new letter names are acoustically close enough to vowels to pass it.

So the wrong assumption is:

> If the user records B/C/D/G/P/T/V/Z with `--save-raw`, the printed benchmark accuracy is a valid measure of those letters.

That assumption is false. In this command, `--save-raw` successfully collects confirmed raw clips, but the printed accuracy is only a measurement against currently enrolled templates, which were `A E I O U`.

## 2. Project rules and constraints that matter

From `AGENTS.md` / `CLAUDE.md`:

- Everything project-related is intended to live on E-drive.
- Read the full primary source before root-cause attribution.
- Do not weaken fail-safe logic to pass a benchmark.
- Live voice test is proof, but it must use the actual changed route.
- One shared recognition producer must be used: `core/domain/recognition.py`.
- The locked v3 vowel recognizer is frozen and must not be casually changed.
- Production isolation matters: experiments should not mutate frozen production state.
- One capture format and one capture script are mandatory; `train_letters.py --benchmark --save-raw` correctly reuses the canonical benchmark capture UI.
- For research/physics questions: first do math/physics analysis, prove assumptions, then propose controlled tests.
- Nexa is personal single-speaker adaptation, not a general multi-speaker recognizer.
- The personal voice corpus under `eval\v2_raw` is the standing real-voice test bed.

This review follows those rules: it does not propose editing the locked v3 recognizer first. It proposes an isolated experiment on the newly saved raw corpus, then only later a gated adoption path.

## 3. Code path read

The command:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\run_record_corpus.ps1 b c d e g p t v z
```

is a thin wrapper around:

```powershell
python scripts\train_letters.py --benchmark --save-raw eval\v2_raw b c d e g p t v z
```

Relevant code facts:

- `scripts\run_record_corpus.ps1` intentionally reuses `train_letters.py --benchmark --save-raw`.
- `scripts\train_letters.py` default letters are vowels only: `["a", "e", "i", "o", "u"]`.
- `scripts\train_letters.py` benchmark mode prints the enrolled set and runs fixed templates with no DB writes.
- `scripts\train_letters.py` `--save-raw` saves raw windows only after typed confirmation.
- `core\domain\recognition.py` ranks each token by minimum DTW distance over that token's templates.
- `core\domain\recognition.py` accepts when `best_distance <= 25.0`.
- `infrastructure\acoustic\__init__.py` extracts 24D MFCC+deltas with C0 and delta-C0 dropped, peak-normalizes the signal, and uses DTW.
- `scripts\enroll_letters.py` captures at `16 kHz`, applies `GAIN = 5.0`, clips to `[-1, 1]`, trims with `thr = max(ABS_FLOOR, REL_K * raw_peak)`, and caps retained speech at `0.9 s`.

The benchmark scoring formula is effectively:

```text
d(x, token) = min over templates t in token of DTW(MFCC(x), MFCC(t))
winner(x) = argmin over enrolled tokens d(x, token)
accepted(x) = min_token d(x, token) <= 25.0
```

If the enrolled token set is only:

```text
V = {A, E, I, O, U}
```

and the prompted token is:

```text
y in {B, C, D, G, P, T, V, Z}
```

then the classifier cannot output `y`. Its output space is `V`, not the full alphabet.

Mathematically, for any untrained token `y not in V`:

```text
P(correct | prompted = y, y not in V) = 0
```

unless "correct" is redefined as "saved raw sample exists", which is not what the benchmark accuracy reports.

## 4. What the benchmark actually measured

The benchmark had 63 trials:

```text
9 letters x 7 styles = 63
```

Only E was enrolled among the prompted letters. Therefore:

```text
maximum possible correct trials = 7 E trials
observed correct trials = 4 E trials
observed accuracy = 4 / 63 = 6.3%
```

A fairer interpretation is:

```text
E-only in-vocabulary accuracy = 4 / 7 = 57.1%
out-of-vocabulary consonant/name trials = 56 / 63
OOV trials correctly rejected as unknown = 0 / 56
OOV trials swallowed as known vowels = 56 / 56
```

So there are two separate failures:

1. Evaluation design failure: using closed-set vowel accuracy as if it measured new letters.
2. OOV rejection failure: unknown letter names are accepted as nearest vowels instead of rejected as unknown.

The first failure explains the terrible `6.3%` number. The second failure is a real recognizer behavior that should be tested separately.

## 5. Confusion evidence

Observed confusion matrix:

```text
B -> E 7/7
C -> E 7/7
D -> E 5/7, A 2/7
E -> E 4/7, A 2/7, U 1/7
G -> E 4/7, A 3/7
P -> E 6/7, A 1/7
T -> E 7/7
V -> E 5/7, A 2/7
Z -> A 5/7, I 2/7
```

This is exactly the phonetic prediction:

- B, C, D, G, P, T, V have letter names with a strong `/i:/` body: "bee", "cee", "dee", "gee", "pee", "tee", "vee".
- E is itself `/i:/`.
- Whole-clip MFCC+DTW gives many frames to the vowel body and few frames to the initial consonant.
- Therefore these letter names collapse toward E.
- Z in Indian/British-style "zed" or American "zee" can vary. The measured Z clips had much lower high-frequency ratio than B/C/T/V and collapsed mostly to A/I in this vowel-only space.

This matches existing project failures:

- F011 says alphabet consonant letter-name recognition is a representation boundary for whole-clip vowel-tuned MFCC+DTW.
- F015 says shared vowel nuclei can dominate short discriminative onsets.
- V2 research says the useful cue for wall letters is often localized onset/burst information, not the whole vowel body.

## 6. Physics proof: why E steals B/C/D/G/P/T/V

A spoken letter name can be modeled as a time sequence:

```text
x(t) = onset consonant cue c(t) + vowel nucleus v(t)
```

For B/C/D/G/P/T/V:

```text
v(t) ≈ /i:/
```

For E:

```text
E(t) ≈ /i:/
```

Let a whole-clip distance be an average over aligned frames:

```text
D(x, E) = (1 / T) * [sum over onset frames local_cost(c, E_onset)
                     + sum over vowel frames local_cost(v, /i:/)]
```

Let:

```text
alpha = onset duration fraction
1 - alpha = vowel-body duration fraction
```

Then approximately:

```text
D(x, E) = alpha * C_onset + (1 - alpha) * C_vowel
```

For `/i:/` family letters:

```text
C_vowel is small
alpha is small
```

Therefore even if the onset is wrong:

```text
D(x, E) stays small when (1 - alpha) * C_vowel dominates the average.
```

That proves why a whole-clip average can prefer E over the true consonant letter unless the representation or weighting gives the onset enough discriminative mass.

The existing V1 DTW formula normalizes by path length:

```text
DTW(a,b) = cumulative_local_cost / (len(a) + len(b))
```

This gives a long shared vowel body many chances to pull the average down.

## 7. Math proof: why the benchmark accuracy cannot be valid for new letters

Let:

```text
Y = prompted label
S = set of enrolled labels
f(x) = recognizer output
```

Current recognizer:

```text
f(x) in S
```

For a prompted label `Y` not in `S`:

```text
Y not in S => f(x) != Y
```

Therefore:

```text
accuracy(Y not in S) = 0
```

The only escape is rejection:

```text
f(x) = UNKNOWN
```

But the current benchmark counts accepted nearest vowels as wrong; it does not treat OOV rejection as the target. Since the reject threshold is `25.0`, and many unknown letter names land at distances `~13-20`, they are accepted as known vowels.

So the 6.3% result is not a mysterious acoustic failure. It is the expected result of asking a closed-set vowel classifier to classify labels outside its label set.

## 8. Physical measurements from the saved corpus

I inspected the saved confirmed raw windows under:

```text
eval\v2_raw
```

For the 2026-07-11 batch, each of B/C/D/E/G/P/T/V/Z has 7 saved clips. Mean measurements:

| letter | n | mean peak | mean trimmed duration | mean ZCR | mean spectral centroid | mean high-frequency ratio |
|---|---:|---:|---:|---:|---:|---:|
| B | 7 | 0.757 | 0.39s | 0.155 | 2286 Hz | 0.486 |
| C | 7 | 0.698 | 0.41s | 0.137 | 1888 Hz | 0.410 |
| D | 7 | 0.327 | 0.38s | 0.133 | 1752 Hz | 0.364 |
| E | 7 | 0.263 | 0.34s | 0.146 | 1627 Hz | 0.324 |
| G | 7 | 0.686 | 0.32s | 0.142 | 1718 Hz | 0.312 |
| P | 7 | 0.495 | 0.42s | 0.125 | 1940 Hz | 0.429 |
| T | 7 | 0.568 | 0.39s | 0.148 | 2088 Hz | 0.469 |
| V | 7 | 0.701 | 0.39s | 0.160 | 2175 Hz | 0.459 |
| Z | 7 | 0.937 | 0.26s | 0.103 | 1517 Hz | 0.137 |

Interpretation:

- B/T/V have higher spectral centroids and high-frequency ratios than E, which means there is consonant/burst/frication information in the raw signal.
- The current production feature drops C0/delta-C0 and peak-normalizes, which helps vowels but weakens absolute energy/burst evidence.
- The vowel body is still long enough that whole-clip MFCC+DTW is attracted to E.
- Z is physically different from the B/C/D/G/P/T/V group; it has lower mean high-frequency ratio in this capture batch and shorter duration. It should be analyzed separately instead of being treated as just another "ee-family" item.

## 9. Where the current assumption is wrong

Wrong assumption 1:

> The command records a new corpus and also fairly evaluates new letters.

Correction:

> The command records a new corpus correctly, but the recognition score is only valid for labels already enrolled in the DB used by benchmark mode.

Wrong assumption 2:

> Because the recognizer heard E for B/C/D/G/P/T/V, the microphone or VAD is broken.

Correction:

> The signal contains consonant cues, but the current vowel-tuned whole-clip representation underweights them. The output label set also lacks the correct labels.

Wrong assumption 3:

> The fix is to tune reject distance, margin, or one threshold.

Correction:

> A threshold cannot make a closed-set recognizer output labels it does not know. A threshold can only reject unknowns. Letter adoption requires templates and a joint gate; wall-letter improvement may require consonant-aware features.

Wrong assumption 4:

> More whole-clip templates alone will definitely solve B/C/D/G/P/T/V.

Correction:

> More templates are necessary for adoption tests, but not sufficient. Prior F010/F011/F015 evidence says whole-clip vowel-tuned MFCC can create cross-token interference when many letter names share the same vowel nucleus.

## 10. What should be tested next

### Test A: Validate that the raw corpus was captured correctly

Goal: confirm the 2026-07-11 clips exist and have reasonable physical stats.

Pass condition:

- 7 clips per target letter for the batch.
- Trimmed duration roughly `0.20s - 0.75s`.
- Peak not mostly below `0.05`.
- Clipping fraction not systematically high.

Why:

This separates capture quality from recognition quality.

### Test B: Treat B/C/D/G/P/T/V/Z as OOV against vowel-only DB

Goal: measure OOV false-accept rate.

Formula:

```text
FAR_oov(tau) = count[d_min(x_oov) <= tau] / count[x_oov]
```

Where:

```text
d_min(x) = min over enrolled vowels of DTW(x, template)
tau = reject threshold
```

Expected from the current benchmark:

```text
FAR_oov(25.0) ≈ 56/56 = 100%
```

Why:

This proves the reject threshold is not an unknown-letter detector for vowel-adjacent letter names.

### Test C: Train in an isolated staging DB, never frozen `baby_state.db`

Goal: determine whether the current engine can learn the 2026-07-11 letters at all without corrupting vowels.

Use a copied/staging DB, not the locked vowel DB.

Minimum pass conditions:

- Per-letter 7-style self benchmark reaches at least `6/7`.
- Joint gate against frozen vowels does not regress protected clips.
- Confusion matrix must be per-letter, not only aggregate accuracy.

Why:

Closed-set "unknown letters heard as vowels" is expected before enrollment. The real question is whether staged enrollment separates them without stealing A/E/I/O/U.

### Test D: Family-specific leave-one-out on the raw corpus

Goal: test separability before touching living memory.

Use:

```text
train = 6 styles of each letter
test = held-out style
repeat for all styles
```

Metrics:

```text
LOO accuracy
per-letter recall
confusion matrix
margin distribution
false steal count against vowels
```

Why:

A two-token or vowel-only result can lie. The dense `/i:/` family must be tested as a family.

### Test E: Compare feature families on the same raw clips

Run at least these representations:

1. Current 24D MFCC+deltas, C0 dropped.
2. MFCC with C0/delta-C0 restored for consonant experiment only.
3. Current MFCC plus ZCR, spectral centroid, high-frequency band energy.
4. Onset-only or onset-weighted auxiliary features, not replacing the whole recognizer.
5. Band-energy/burst features for B/P/T/C/G/D and frication features for V/Z.

Do not ship any of these directly. Score them offline first.

Why:

Physics says consonants carry identity in burst/frication/onset energy; current vowel features intentionally discard or dilute part of that evidence.

### Test F: Calibrated reject/unknown test

Goal: create a real unknown detector.

Use two distributions:

```text
known distances: d_self(x_known)
unknown distances: d_min(x_oov)
```

Pick `tau` by ROC/DET tradeoff, not by one anecdote:

```text
TPR_known(tau) = P(d_self <= tau)
FPR_oov(tau) = P(d_oov <= tau)
```

If these distributions overlap heavily, distance threshold alone cannot solve OOV. Then the system needs a coarse family router or an explicit "not in my learned alphabet yet" mode.

## 11. Formula set to use

### 11.1 DTW distance

For feature sequences:

```text
A = (a_1 ... a_n)
B = (b_1 ... b_m)
```

Local cost:

```text
c(i,j) = ||a_i - b_j||_2
```

Recurrence:

```text
D(i,j) = c(i,j) + min[D(i-1,j), D(i,j-1), D(i-1,j-1)]
```

Normalized score:

```text
score(A,B) = D(n,m) / (n + m)
```

This is what makes long shared vowel bodies powerful: many low-cost aligned vowel frames reduce the average.

### 11.2 Nearest-template classifier

```text
d_k(x) = min_j score(x, template_{k,j})
y_hat = argmin_k d_k(x)
margin = second_min_k d_k(x) - min_k d_k(x)
accept = min_k d_k(x) <= tau
```

Current:

```text
tau = 25.0
close_margin = 1.5
```

### 11.3 OOV false accept

```text
FAR_oov = P[min_k d_k(x_oov) <= tau]
```

If `FAR_oov` is high, unknowns are swallowed as known labels.

### 11.4 Fisher separability for candidate features

For feature `q` and classes `k`:

```text
F(q) = Var_k(mean(q | k)) / mean_k Var(q | k)
```

Useful features have high between-letter variance and low within-letter/style variance.

Project V2 research already found that sensible physical features can be ranked this way, and pitch ranking low is a good sanity check.

### 11.5 Onset dominance requirement

Let:

```text
alpha = onset fraction
C_onset = discriminative onset cost
C_body = shared vowel body cost
```

Whole-clip score:

```text
D = alpha*C_onset + (1-alpha)*C_body
```

If `alpha` is small, onset must be weighted by `w`:

```text
D_w = w*alpha*C_onset + (1-alpha)*C_body
```

For onset to flip the winner:

```text
w > body_advantage / onset_advantage
```

Prior F015 says naive onset-weighted DTW up to 3x did not solve Y/I. Therefore, for `/i:/` family, do not assume weighting alone will work. Test consonant-aware representation, not only DTW weights.

## 12. Recommended next run order

1. Freeze this 2026-07-11 benchmark as a corpus-capture run, not an accuracy run.
2. Add a note beside the log: "accuracy invalid for untrained labels; enrolled set was A/E/I/O/U."
3. Run an offline raw-corpus separability notebook/script on `eval\v2_raw\b,c,d,e,g,p,t,v,z`.
4. Measure current MFCC LOO within the new family.
5. Measure OOV false-accept against the vowel DB.
6. Try consonant-aware features offline.
7. Only if offline separability is promising, stage-train in a copied DB.
8. Run the joint gate against protected vowels.
9. Adopt only letters that pass per-letter and joint gates.

## 13. Suggested project note text

```text
2026-07-11 b/c/d/e/g/p/t/v/z run:
This run is valid as raw corpus capture under Rule 15 (`--benchmark --save-raw`), but its printed accuracy
is not a valid new-letter accuracy measurement because the enrolled recognizer set was only A E I O U.
All non-E prompts were OOV. The 6.3% number should be read as "vowel-only closed-set recognizer swallowed
OOV /i:/ family letters as vowels", not as "B/C/D/G/P/T/V/Z training failed."
Next proof must be offline family separability + OOV false-accept + staged DB gate.
```

## 14. Bottom line

Do not fix this by relaxing gates or changing the frozen vowel recognizer.

The mathematically correct fix is to split the problem:

- Corpus capture: already succeeded.
- OOV detection: currently fails for vowel-adjacent unknowns.
- New-letter adoption: requires isolated staged training and joint gates.
- Wall-letter physics: likely requires consonant/onset/burst-aware features if current MFCC LOO fails.

The most important proof is:

```text
An untrained closed-set recognizer cannot correctly output labels outside its enrolled set.
```

Everything else should be tested after that, in isolation, with the saved corpus.
