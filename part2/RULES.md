# Part 2 decision rules

Frozen on 2026-12-03, before any Part 2 data existed. The commit that adds this file is the timestamp.

Source: the Part 2 plan v2 ([docs/plan_v2.docx](docs/plan_v2.docx), Maryam Zafar, revised 1 December 2026), approved
by the team without changes. The professor's review is pending. Changes are allowed only before the final test
(stage 4) and are listed in the change log at the end, with the date and the reason. Nothing here changes after the
test has been run.

Sections 1 to 8 restate v2 section 6 and the gates of v2 section 7. Section 9 settles the details that v2 leaves open.

## 1. Setting

- Model: Qwen3-VL-4B-Instruct at the revision pinned in Part 1 (`src/tangle/config.py`), float16, greedy decoding,
  the same prompt as Study 3 and Part 1.
- Data: Objects-VQA, the four cluttered versions (random_objects, lookalikes, text_traps, everything) and their clean
  twins. Splits are by scene: 350 train, 75 validation, 75 test.
- Edit point: the residual stream at the 256 image tokens as it enters decoder layer 16 of 36. This is the hook of
  Part 1's `cut_16` row. Layer 20 is the second choice (rule 9.7).
- Edit scope: all 256 image tokens, with no pixel mask. The image comes before the question, so the edit does not
  depend on the question.
- Notation: h is an image-token activation, h_x the activation in the cluttered image and h_c the same square in the
  clean twin. A is the plain cluttered image, D the plain clean image.

## 2. Primary test

Five-fold cross-fitting over the 425 scenes outside validation ([folds.csv](folds.csv)). With every setting frozen
(section 10), each fold's editor is trained on the other 340 scenes and edits its own 85 scenes, so the 1,700 cluttered
images are each edited once, by an editor that never saw their scene. Validation scenes are never tested.

    gap closed = (acc_after - acc_A) / (acc_D - acc_A)

Accuracy is exact match from `scripts/vqa_scoring.py`. Gap closed is a ratio of sums over images, pooled over the four
cluttered versions. Its 95% range comes from 10,000 bootstrap resamples over scenes.

**Success: the 95% range of gap closed is above 0.**

## 3. Required comparison

To say that the clutter slots did it: **the partitioned SAE edit minus a norm-matched random edit** (rule 9.9) has a
95% range of the accuracy difference above 0. Part 1's B_noise row showed that a random push of leak size can raise
accuracy by itself (+4.7 [3.1, 6.2] points), so a rule that the random edit "must not help" would be the wrong rule.

## 4. Reported alongside

- The linear editors (a) and (b) and the plain SAE, at the same k and α.
- Random clutter slots at the same k (does the ranking matter?).
- Share of the ceiling reached: `cut16_all` for the all-token edit, `cut16_U` for the untouched-only edit (Part 1's
  rule was to untangle the untouched notes).
- Clean images must not get worse: on the 425 clean images, each edited by its fold's editor, the upper end of the
  95% range of the accuracy drop (plain clean minus edited clean) stays below 2 points. The log-probability change is
  reported.
- Per version, with an exact McNemar test against A. Predictions: random_objects gains little (7.3 points to win on the
  425 scenes), look-alikes gain most at layer 16, text traps gain least from a layer-16 edit.
- Over- and under-counting rates from the scorer.
- The official 75-scene test split on its own, for comparison with v1.

## 5. What each outcome means

| Result | Reading |
|---|---|
| Gap closed above 0, beats the random edit, beats the linear editors | Sparse clutter slots untangle the clutter. RQ3: yes. |
| Gap closed above 0, beats the random edit, about equal to linear | The clutter sits in a low-rank linear subspace; the SAE adds names, not accuracy. RQ3: yes, said plainly. |
| Gap closed above 0, does not beat the random edit | Edits help, but not through the clutter features. RQ3: not shown. |
| Gap closed not above 0, ceiling (`cut16_all`) clearly above A | Removable in principle; our editor failed. Report it, then try two layers. |
| Ceiling not above A (gate G1) | A one-layer edit cannot fix it. Known before training; change the design. |

## 6. Gates

Both gates use the 75 validation scenes (300 cluttered images) and the same rule: **a gate passes if the accuracy
gain over A is above 0 as a point estimate AND the 95% range of the gain in log-probability of the correct answer
(teacher-forced, 10,000 scene resamples) is above 0.** 300 images cannot resolve small accuracy gains, so a gate
stops only clear dead ends. The final test keeps the stricter rule of section 2.

- **G1, after stage 1 (ceiling):** `cut16_all` against A. Pass: go on to stage 2. Fail: stop; a two-layer edit
  (layers 16 and 20) needs its own written plan before any training.
- **G2, after stage 2 (cheap editors):** the MLP denoiser against A, with the model in the loop. Pass: go on to the
  SAEs. Fail: stop. The denoiser is the best any per-token edit at this layer can do, so no SAE would help.

## 7. Built-in checks (all must pass before any result is read)

- Every edit row with nothing switched off gives logits identical to the plain cluttered row (A), exactly.
- In the ceiling run, A equals plain cluttered and D equals plain clean, exactly (answers and logits).
- The oracle edit (replace h with its clean twin at layer 16) gives the answers of the stage-1 `cut16_all` row and
  the same log-probability of the correct answer, exactly (both runs use batches of 8 rows; a run whose batches
  differ in size states its tolerance here before it runs). This shows the hook acts at the edit layer on the image
  tokens. (Changed 2026-12-04, see the change log.)
- On 20 validation scenes, the edit made inside the hook equals the editor run outside the model on the same notes,
  exactly. How far the notes the hook edits are from the saved activations the editors were fitted on (batch
  rounding), and the edit computed from the saved activations, are reported, not judged. (Changed 2026-12-04, see the
  change log.)
- Activations recorded at layer 18 for the first 20 scenes give the same object and background means as Part 1's
  saved notes (one picture per pass, as Part 1 recorded them).
- Two passes of the same clean picture give identical activations. No NaN or inf anywhere. 100% of answers parsed.
- Clutter-block activity on clean tokens is near 0 (the threshold of rule 9.4) before the test is run.
- Split hygiene, asserted in the code: no editor is trained on a scene it edits in the test; validation scenes are
  never trained on in the test and never tested; the test is run once.
- Cross-run checks (rule 9.11).

## 8. Mechanism checks (no extra model run)

- Leak left after the edit, 1 − cos(h′, h_c) against 1 − cos(h, h_c), per square type (object, background, clutter).
- Version information left by the edit: Part 1's probe 2 (standardised features, logistic regression with C = 1,
  5 folds grouped by scene, chance 25%) on the mean of h′ − h_c against h − h_c over the same squares. A probe on the
  task code z_t would be at chance by construction, so it is not used.
- Clutter-block activity on clean tokens.

## 9. Details settled before any data

1. **α is the fraction of a slot that is kept.** A switched-off slot is set to α·z: α = 0 is fully off, 0.5 half off,
   −0.5 reversed. The edit is h′ = h − s⁻¹ Σ_switched-off (1 − α)·z_c,i·d_i, so with nothing switched off h′ = h
   exactly. (v2 writes the factor as α, which would make its α = 0 a no-op.)
2. **Token types and w_type.** Square types follow Part 1: clutter = any pixel differs from the clean twin; object =
   untouched and overlapping a target's box; background = the other untouched squares. In the weighted leak loss,
   object, background and clutter squares each carry one third of the total on the training scenes, using the leak
   sizes measured in stage 2. Clean pairs (target 0) take the object or background weight of their square.
3. **Normalisation.** Subtract the mean of the training tokens and scale by s so the mean norm is √2560. Fitted again
   on every training set (the 350 train scenes, then each fold's 340 scenes).
4. **Choosing an editor's own settings** (offline, on validation): the lowest weighted leak loss on validation tokens
   (clean pairs included), among settings whose edit is quiet on clean tokens: the mean edit norm on clean tokens is
   below 5% of the mean leak norm on cluttered background tokens. For the plain SAE: the lowest validation
   reconstruction error.
5. **Cheap editors.** (a) the top-k leak directions (principal directions of the weighted leak) ablated to the clean
   mean, h − P_k(h − μ_clean), k from 1, 4, 16, 64; (b) reduced-rank ridge regression of the leak, h − (Âh + b),
   rank from 16, 64, 256, three ridge strengths; (c) an MLP denoiser 2560 → 2048 → 2560 that predicts the leak,
   trained on the weighted leak loss with early stopping on validation. All are trained on the 350 train scenes.
6. **SAE settings.** Partitioned SAE v2: one encoder; task block TopK with k = 32 of 4,096 slots and AuxK; clutter
   block ReLU with an L1 penalty and no fixed k; unit-norm decoder columns; encoder initialised as the decoder
   transposed. Loss L_clean + w_type·L_leak + λ₁‖z_c‖₁ + λ_inv·L_inv + λ_aux·AuxK with λ_inv = 1 (off for the first
   10% of steps, then ramped up), λ_aux = 1/32. Grid at layer 16: clutter slots 128 or 256 × λ₁ 3e-4, 1e-3 or 3e-3
   (6 runs); plain TopK SAE with 4,096 or 8,192 slots and k = 32 (2 runs). Adam, learning rate 2e-4, batches of
   4,096 pairs, early stopping on the validation leak loss (patience 3 epochs, at most 50). The chosen partitioned
   setting is also trained at layer 20.
7. **Ranking clutter slots.** Candidates are the slots that fire more on cluttered than on clean tokens. They are
   ranked by attribution on the validation images: the first-order gain in log-probability of the correct answer
   from removing the slot, using the gradient at the edit layer. The top 16 are also checked by direct ablation
   (log-probability only).
8. **k, α and the layer.** Sweep k = 1, 4, 16, 64 and all × α = 0, 0.5, −0.5, at layer 16 and at layer 20, on the
   validation images with the model in the loop. Pick the highest validation accuracy; ties go to the larger
   log-probability gain, then to layer 16.
9. **Plain SAE and controls.** The plain SAE uses the chosen k and α. Its features are ranked by mean activation on
   cluttered tokens minus their clean twins, on the training scenes. The random edit has, per token, the same length
   as the partitioned SAE's edit and a random Gaussian direction, seeded by image. Random slots are k clutter slots
   drawn at random, seeded by image.
10. **Folds.** A permutation (seed 0) of the 425 scene ids outside validation, cut into 5 folds of 85, written to
    [folds.csv](folds.csv). In the test, each fold's editors are trained with the frozen settings, including the
    number of epochs found in stage 3, so validation is not used again for stopping.
11. **Cross-run checks.** The plain clean and plain cluttered answers of each Part 2 run match Part 1's full run for at
    least 99% of images, and `cut16_U`'s pooled log-probability gain over A is within 0.05 nats of Part 1's `cut_16`
    (3.09).

## 10. Frozen settings (filled in after stage 3, before the test)

Frozen on 2026-12-05, from the stage 2 run (Kaggle version 18) and the stage 3 run (Kaggle version 22), on the 75
validation scenes only; the test has not been run. The commit that fills this table is the timestamp. The same values
are in `FROZEN` in `src/untangle/config.py`. Choice tables: [stats/editors](analysis/stats/editors_qwen4b_objects.md),
[stats/sweep](analysis/stats/sweep_qwen4b_objects.md).

| Setting | Value |
|---|---|
| Edit layer | 16 (rule 9.8: the sweep row `sae16_kall_a-0.5` had the highest validation accuracy) |
| Partitioned SAE (clutter slots, λ₁, epochs) | 256 clutter slots, λ₁ = 3e-3, 41 epochs (task block 4,096 slots, TopK 32). Rule 9.4: the only quiet settings were the two with λ₁ = 3e-3, and this one had the lower validation leak loss (0.349) |
| k and α | k = all (every one of the 256 clutter slots; all 256 fire more on cluttered tokens), α = −0.5 |
| Plain SAE (slots, epochs) | 8,192 slots, TopK 32, 50 epochs (the most allowed); it switches off its top 256 features at α = −0.5 (change log, 2026-12-05) |
| Linear editors (k; rank and ridge) and MLP epochs | lin_a k = 1; lin_b rank 16, ridge strength 0.1 × the mean variance; MLP 46 epochs. None was quiet, so rule 9.4's fallback chose each. They are used as in stage 2, with no α |

## 11. Reference numbers from Part 1

Objects, Qwen3-VL-4B, pooled over the four cluttered versions (accuracy %). Compare each result with the column of the
scenes it was tested on.

| Run | All 500 | Outside validation 425 | Test 75 | Validation 75 |
|---|---|---|---|---|
| A, plain cluttered | 47.4 | 47.4 | 52.0 | 47.7 |
| B, untouched squares clean at every layer (a reference, not a bound) | 76.0 | 75.6 | 77.7 | 78.3 |
| D, plain clean | 97.2 | 96.9 | 100.0 | 98.7 |
| D − A | 49.8 | 49.5 | 48.0 | 51.0 |
| `cut_16` log-probability gain (nats) | 3.09 | 3.09 | 2.89 | 3.10 |

## 12. Gemma 4 E4B replication (fixed before any Gemma data)

The optional replication of section 6 of the plan. It runs the same code, rules and gates on Gemma 4 E4B (Part 1's
pinned revision), Objects-VQA, with these differences only. Nothing below changes Qwen's results.

1. **Why Gemma needs its own layer.** Gemma 4 E4B has 42 decoder layers, and layers 24 to 41 do not make their own
   keys and values: they reuse those of layers 22 and 23. The question reads the picture only through keys and values,
   so clean notes entering layer 24 or later cannot change the answer. The edit layer must be 23 or earlier.
2. **Stage 1a, layer sweep (new).** On the 75 validation scenes only, each cluttered picture is answered with clean
   notes on all 256 image tokens at one layer: 4, 8, 12, 16, 20, 22 and 23 (`cutL_all`). A row with clean notes
   entering layer 24 (`cut24_all`) is a built-in check: its logits must equal plain cluttered exactly.
3. **Layer rule.** The edit layer is the latest sweep layer whose `cutL_all` closes at least 90% of D − A (pooled
   accuracy, validation). The second choice is the next sweep layer after it. If no layer reaches 90%, the layer with
   the largest share is taken and the second choice is the next layer after it. The rule copies how Qwen's layers
   were picked: Qwen's `cut16_all` closes 99% and `cut20_all` 62%. Taking the layer with the largest share instead
   would pick the earliest layer by construction, because clean notes from an early layer reach the question in more
   layers. The chosen layers are written into `LAYERS` in `src/untangle/config.py` before any later stage runs.
4. **Gemma's per layer input.** Gemma also feeds every decoder layer a small input built from each token's starting
   notes, so it still carries the cluttered picture after any edit. No editor changes it: every edit row keeps its
   cluttered per layer input at every layer. The oracle edit and the ceiling's `cutL_all` and `cutL_U` rows therefore
   change the notes at one layer only, and gate G1 reads `cutL_all` with the cluttered per layer input, which is the
   most any per-token editor at that layer can reach. The full ceiling (stage 1) also reports `cutL_all_side`, which
   adds the clean per layer input from the cut layer on, so the report can say how much clutter that input carries.
5. **Batches.** The full ceiling keeps Qwen's first batch of 8 rows (clean, cluttered, A, D, `cutL_U`, `cutL_all` at
   the two chosen layers), so rule 7's exact oracle check still applies. A second batch holds `cutL_all_side` at both
   layers and `cut24_all`. The sweep uses two batches of 8 and 6 rows.
6. **Settings.** Stages 2 and 3 are run again on Gemma's validation scenes with the grids of sections 9 and 10, and
   rule 9.4 chooses Gemma's own settings. They are written into `FROZEN_BY_MODEL` before Gemma's test. The code
   refuses to run a stage that needs the edit layers or the frozen settings before they are written.
7. **Reading.** Section 5's table applies as written. The replication supports the main result if its primary test
   and its required comparison (sections 2 and 3) both hold. Either way it is reported, and differences between the
   two models are described, not explained after the fact.
8. **Compute.** Gemma does not fit on one T4, so one copy is split over both GPUs and every stage that runs the model
   has one worker; stages that only train editors or read saved activations use both GPUs. Runs that pass Kaggle's
   12-hour limit continue from their results folder (RESUME), and each new session records the activations again.

## Change log

- 2026-12-03: frozen as above.
- 2026-12-03, before any editor was fitted (clarifications the code needed; no data had been seen):
  rule 9.4: if no setting of an editor is quiet, the setting with the smallest mean edit on clean tokens is taken and
  the report says so. Rule 9.5: the three ridge strengths are 1e-3, 1e-2 and 1e-1 times the mean variance of the
  normalised notes; the MLP is trained with Adam at learning rate 1e-4 on batches of 4,096 pairs, its last layer
  starting at zero so it starts as no edit. Rule 9.2: the leak shares are measured on the cluttered training tokens
  (clean tokens have no leak). The 1 − cos leak of rule 8 and the leak table use the same square types as rule 9.2.
- 2026-12-04, after the stage 2 probe (4 scenes, editors fitted on 3 scenes; only the health checks were read):
  the rule 7 check "offline edit equals the edit inside the hook, relative difference below 1e-2" could not pass with
  correct code. On the T4 the saved activations (one picture per pass) and the notes inside a 4 to 7 row batch differ
  by 0.6 to 1.0% from rounding alone, and the check divided by the size of the edit, which magnifies that rounding (up
  to 2.4% in the probe) and grows without limit for an editor that is quiet on clean tokens. A wrong 1/s scale is
  already caught elsewhere: the fit scores every editor on validation through the same function the hook calls. The
  check is replaced by two that separate the causes: the hook's edit equals the editor's own output on the same notes
  (exact), and the hook's notes equal the saved ones within 3e-2 of their size. The yardstick for 3e-2 is Part 1's
  saved notes: the mean background note moves by 16 to 20% from layer 6 to 8 and by at least 54% from layer 12 to 18.
- 2026-12-04, after the stage 2 full run (only the health report was read; no editor result had been read): the
  input check of the entry above failed on 1 of 100 validation pictures (3.6e-2; median 7e-3, 99 of 100 below 2e-2).
  This is batch rounding: the GPU runs are deterministic (the two probes gave bit-identical numbers), and the 3e-2
  limit had been set from the 2 probe scenes only. The check's purpose, catching a wrong layer or wrong token
  positions, is met by a stronger check that needs no limit: the oracle row's log-probability of the correct answer
  equals the stage-1 `cut16_all` row exactly on all 300 cluttered validation pictures, while the `cut20_all` row
  differs from it by up to 29.7 nats and the D row by up to 13.8. The oracle check now compares log-probabilities as
  well as answers, and the input gap is reported only.
- 2026-12-04, before any autoencoder was trained (clarifications the stage 3 code needed; no autoencoder data had been
  seen): rule 9.6: every squared term of the loss is averaged over the 2,560 dimensions, as in the stage 2 leak loss,
  and the L1 term is the plain sum over clutter slots; the task block is ReLU after TopK; λ_inv is 0 for the first
  10% of the most steps (50 epochs) and rises linearly to 1 over the next 10%; AuxK rebuilds the error of the clean
  notes from the 512 strongest dead task slots, a slot being dead when it has not fired in the last 100 batches; the
  plain SAE rebuilds every image token of the training pictures (clean and cluttered) and stops early on the
  validation rebuild error. Rule 9.7: "fires more" means a higher mean activation on the tokens of the cluttered
  validation pictures than on those of the clean ones; the gradient is taken in the float16 model with the loss scaled
  by 1,024 (unscaled if that overflows), one picture per pass; the direct ablation of the top 16 is reported next to
  the ranking (Spearman correlation) and does not change it. Rule 9.8: "all" switches off every clutter slot (the edit
  the leak loss trains); a k above the number of candidates takes every candidate; each cluttered validation picture
  runs its sweep in two batches after the plain rows, the first of 8 rows holding the oracle rows of both layers so
  rule 7's exact check applies to them; clean pictures get the sweep too (reported, not used for the choice). Rule 9.9:
  the plain SAE's feature ranking uses the training scenes, as written.
- 2026-12-05, after the stage 3 run and before any stage 4 code or data (the sweep chose k = all, which the rules did
  not foresee in three places): (1) rules 4 and 9.9, random clutter slots at the same k: at k = all every clutter slot
  is switched off, so that row would equal the SAE row. It is not run, and the report says the ranking is not tested by
  the chosen edit; the stage 3 ranking table (attribution against direct ablation) is reported instead. (2) Rule 9.9,
  the plain SAE at the chosen k: it has no clutter block, so k = all is read as the same number of features as the
  partitioned edit switches off, its top 256 by the training-scene ranking (refitted on each fold's 340 scenes), at
  α = −0.5. (3) Rule 4, "the linear editors and the plain SAE at the same k and α": k and α apply to the plain SAE only;
  lin_a, lin_b and the MLP keep the settings rule 9.4 chose for them in stage 2 and have no α. (4) Rule 7, quiet before
  the test: the check uses the edit at the chosen α, which is 1.5 times the α = 0 edit (0.99 on validation against the
  limit 1.36), on each fold's own limit. (5) With k = all the partitioned edit needs no ranking in the test. Recorded,
  not changed: α = −0.5 is the end of the swept grid, so a stronger reversal might do better on validation; the grid is
  not widened, because it was fixed before the data.
- 2026-12-05, stage 4 code written, before the test was run (no test data existed): (1) Correction of the entry above:
  rule 9.4's limit is measured on the validation tokens, so it is the same for every fold (1.36), not a limit of each
  fold. The test refuses to start unless every fold's SAE edit at α = −0.5 is below it on the clean validation tokens.
  (2) Rule 7, oracle: each cluttered picture runs two batches after its plain rows. The first has 8 rows (nothing,
  oracle, sae, sae_random, sae_untouched, mlp), so the oracle must equal the stage 1 `cut16_all` row exactly, as
  before. The second holds lin_a, lin_b and plain_sae. Each clean picture runs one batch of 8 rows. (3) Each fold's
  editors are trained for the frozen number of epochs with no early stopping; their validation numbers are reported
  only. Each fold refits the normalisation, the type weights and the plain SAE's feature ranking on its 340 scenes.
  (4) Section 5: "beats the linear editors" means the 95% ranges of SAE − lin_a and SAE − lin_b (pooled accuracy) are
  both above 0; otherwise the second row of the table applies, and both differences are reported. "Ceiling clearly
  above A" means the 95% range of oracle − A is above 0. (5) Section 4: sae_untouched is the chosen edit applied to
  the untouched squares only (the clutter squares keep their notes). Its share of the ceiling uses stage 1's `cut16_U`
  rows on the same pictures; the all-token edit's share uses the oracle row. Over- and under-counting are the shares
  of pictures whose total count error (from the scorer) is above or below 0. The per-fold accuracies are reported.
  (6) Rule 8: the edit is computed from the saved activations, as the hook would make it. 1 − cos with the clean twin
  is pooled over the tokens of each square type. Probe 2 reads, for each cluttered picture, the mean of h′ − h_c (and
  of h − h_c) over its untouched squares, with Part 1's settings. The editors read are sae, sae_random, lin_a, lin_b,
  plain_sae and mlp. (7) Rule 9.11's plain-answer check (at least 99% equal to Part 1) is applied to the test run.
- 2026-12-05, before any Gemma data: section 12 added for the optional Gemma 4 E4B replication (layer sweep, layer
  rule, per layer input, batches). Qwen's rules and results are unchanged.
- 2026-12-07, Gemma stage 1a done (layer sweep, 300 validation pictures, all built-in checks pass, `cut24_all` equal to
  plain cluttered exactly): shares of D − A at layers 4, 8, 12, 16, 20, 22, 23 were −5.4, −5.4, 64.9, 99.1, 45.9, 35.1
  and 24.3%. Rule 12.3 picks layer 16 with 20 as the second choice, written into `LAYERS` before any later stage.
- 2026-12-08, Gemma stage 1 done (full ceiling, 2000 cluttered pictures, 25 of 25 chunks, 8.2 h): A and D equal plain
  cluttered and plain clean exactly, every answer parsed, no non-finite values, and `cut24_all` logits equal the plain
  cluttered row of its own batch exactly. The health report's `cut24_all` check also required its answers to equal the
  plain cluttered answers of the first batch, which is stricter than rule 12.1 (logits only): the two batches differ
  in size (10 and 5 rows), the log-probabilities of the two rows differ by batch rounding (median 0.0025 nats), and 4
  of 2000 answers (each one count off on a near tie) differed. The check now judges the same-batch logits as rule 12.1
  says and reports the cross-batch answer match. No result changes. Gate G1 (`cut16_all` against A on validation):
  accuracy +36.7 [28.7, 44.3] points, log p +3.25 [2.43, 4.11] nats, pass.
- 2026-12-10, Gemma stage 2 done (Kaggle notebookabf1b8ee1c, 1.3 h, every check passes, including the oracle row equal
  to the stage 1 `cut16_all` row in answers and log p on all 300 cluttered validation pictures): the MLP denoiser
  against A on validation, accuracy +24.3 [16.7, 31.7] points, log p +2.77 [2.01, 3.59] nats, so gate G2 passes
  (65.8% of D − A). No editor was quiet, so rule 9.4's fallback chose lin_a k = 1, lin_b rank 16 strength 0.1, and
  the MLP at its best epoch, 34.
- 2026-12-12, Gemma stage 3 done (Kaggle notebookd1d8f259c3, 8.2 h, every check passes): as for Qwen, only the two
  λ₁ = 3e-3 partitioned settings were quiet, and 256 clutter slots had the lower validation leak loss (0.2155, best
  epoch 50); all 256 clutter slots fire more on cluttered tokens; the plain SAE with the lowest rebuild error is
  plain8192 (50 epochs). Rule 9.8 chose `sae16_kall_a-0.5`: 75.3% against A 52.3% on validation (+23.0 [16.0, 29.7]
  points, 62.2% of D − A). These are Qwen's settings except the epochs (partitioned 50, MLP 34). The 2026-12-05
  readings of k = all apply as written (no random-slot row; the plain SAE switches off its top 256 features at
  α = −0.5; the linear editors and the MLP have no α). Quiet before the test: the α = −0.5 edit is 1.5 × the α = 0
  edit, 1.87 against Gemma's validation limit 2.485. Written into `FROZEN_BY_MODEL["gemma4e4b"]` before any Gemma
  stage 4 code was run or any test data existed.
- 2026-12-20, Gemma stage 4 done (Kaggle notebook5e1c49163e, run once at commit 8332440, 11.05 h; analysis
  notebook168daf6c11): every check passes, including every fold's SAE quiet on clean tokens (1.95 to 2.09 against
  2.485) and the oracle equal to the stage 1 `cut16_all` row on all 1,700 pictures. Primary test: the SAE edit closes
  64.2 [58.2, 70.2]% of the gap, so it succeeds; SAE minus the norm-matched random edit +22.8 [20.0, 25.6] points;
  SAE minus lin_a +25.5, minus lin_b +22.7 points, so by section 5 sparse clutter slots untangle the clutter (RQ3: yes).
  The clean check of section 4 fails: the drop is 1.9 [0.2, 3.8] points, so its upper end is not below 2 points. It is
  reported, as section 4 says, and changes no other reading. The test-stage probe's quiet check failed as expected
  (4 training scenes per fold); evaluate.py exempts probes from that gate by design.
