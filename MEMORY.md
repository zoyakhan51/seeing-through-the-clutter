# MEMORY: everything about the project, in one place

Hand-over file for the team. It records what the project is, what has been built and found, how the code works,
what went wrong along the way, and what to do next. Written 2026-11-27 by Mohid Ali (repo owner) for the teammates
who continue the work. If this file and another document disagree, the code, `config.py` and the reports in
`results/` win; tell Mohid so this file can be corrected.

Read in this order: section 1 (what and why), section 5 (findings), section 10 (what is next). The rest is reference.

---

## 1. The project in brief

**Seeing Through the Clutter: Disentangling Distractors in Vision-Language Models.** Course: Advanced Topics in
Machine Learning (ATML), Group 16: Zoya Khan, Zehra Talat, Maryam Zafar, Mohid Ali.

**Hypothesis, in two halves**

1. When a VQA image mixes the things the question is about with clutter (squiggles, look-alikes, text, other lines),
   a vision-language model (VLM) gets worse. **Shown** by Study 3 (section 4).
2. It gets worse because the model's image representation **entangles** clutter information with the
   task-relevant information, and **disentangling** it (removing the clutter part) should bring accuracy back.
   Part 1 of the next phase **shows the entanglement** (done, section 5). Part 2 **removes it with a sparse
   autoencoder** (SAE) (not started, section 10).

**Research questions**

- RQ1 effect: how much does each clutter type lower accuracy?
- RQ2 entanglement: does clutter leak into the representation of targets whose pixels did not change, and does that
  leak cause errors?
- RQ3 disentanglement: can an SAE separate task-relevant features from clutter features so that switching off the
  clutter features improves accuracy? Success for RQ3 = accuracy clearly **higher than before** the fix (gap closed
  above 0). It does not have to reach the clean level (Mohid's explicit choice).

**The key design trick.** Every dataset draws each **scene** in several **versions** that differ only in the
distractors. The targets are pixel-identical across a scene's versions, so the correct answer is identical and any
accuracy drop is caused by the distractors. The validator also enforces that outside the distractor areas the
cluttered image is byte-identical to the clean one. That byte-identity is what makes the Part 1 "leak test" possible:
a square of the picture whose pixels did not change should get an identical internal representation unless clutter
leaked into it.

## 2. Status at a glance (2026-12-05)

| Piece | State |
|---|---|
| 4 datasets (12,500 images) | built, validated, on Hugging Face (private org `atml-shapes-vqa`) |
| Study 3 (accuracy drops, behaviour) | done by teammates; reports in `results/` |
| Proposal (block diagram + project description) | done; 5-page and 2-page PDFs in the repo root |
| Part 1 (show the entanglement) | **done**: Qwen3-VL-4B (main), Qwen3-VL-8B and Gemma 4 E4B (replications) |
| Part 1 report | done: `Is the Clutter Tangled In - Part 1 Report (Group 16).pdf` (8 pages, Qwen results) |
| Gemma 4 E4B replication | done by Zoya (code in this repo since 2026-11-27, results in `results/gemma4e4b_objects_full_results.md.pdf`) |
| Part 2 (SAE, RQ3) | **started 2026-12-03**: plan v2 approved by the team, rules frozen in `part2/RULES.md`; gates G1 and G2 passed (2026-12-04); SAEs trained and settings frozen on validation (2026-12-05); **final test (stage 4) done 2026-12-05: success, the SAE edit closes 37.0 [33.0, 41.1]% of the gap and beats the random and linear edits (RQ3: yes)**; the write-up (stage 5) is next; code, runs and results in `part2/` (section 10.1) |
| Part 2 Gemma 4 E4B replication | **done 2026-12-20** by Zoya on her fork (branch `gemma-part2`): same rules (RULES.md section 12), layer 16 chosen by a pre-registered sweep, G1 and G2 pass, Qwen's settings except the epochs; **final test: the SAE edit closes 64.2 [58.2, 70.2]% of the gap (51.4% → 77.0%), beats the random edit by 22.8 points and both linear edits, and ties the MLP (RQ3: yes)**; the clean-picture check fails narrowly (−1.9 [0.2, 3.8] points); reports in `part2/analysis/stats/test_gemma4e4b_objects.md` and `part2/analysis/checks/gemma4e4b_kaggle_test_01.md` |

## 3. Datasets

All: 500 scenes, 512 x 512 PNG, seed 42, split **by scene** 350 / 75 / 75 (train / validation / test), so every
version of a scene lands in the same split. 12,500 images in total. Hub pages:
`https://huggingface.co/datasets/<repo>`. All repos are private; load them as a member of the org.

| Dataset | Generator (`scripts/`) | Local folder (`data/`, not in git) | `image_id` prefix | HF repo (org `atml-shapes-vqa`) |
|---|---|---|---|---|
| Shapes-VQA v1.0 (4 versions, 2,000 images) | `generate_dataset.py` | `shapes_vqa_dataset/` | `scene_` | `shapes-vqa-distractors` |
| Shapes-VQA Hard v1.2 (10 versions, 5,000) | `generate_hard_dataset.py` | `shapes_vqa_hard/` | `hard_` | `shapes-vqa-hard` |
| Objects-VQA v1.0 (5 versions, 2,500) | `generate_objects_dataset.py` | `objects_vqa/` | `obj_` | `objects-vqa` |
| Lines-VQA v1.0 (6 versions, 3,000) | `generate_lines_dataset.py` | `lines_vqa/` | `line_` | `lines-vqa` |

- **Shapes-VQA:** count circle / triangle / square / star (outlines). Versions `clean`, `squiggles`, `blobs`,
  `lookalikes` (a gap in the outline, or one wavy side). 2, 4 or 6 distractors; versions 1-3 put their distractors in
  the same spots, sizes and colours, so they differ only in how much the clutter resembles a target.
- **Shapes-VQA Hard:** count the four shapes **of one colour** named in the question (`target_color` column).
  Versions `clean`, `wrong_color`, `lookalikes`, `text_traps` (e.g. `star: 4`, always false), `everything` (exact union
  of the previous three: 6/9/12 traps), `squiggles_2/_4/_8/_16` (scribbles with 2-16 curves, v1.1), `other_shapes`
  (heart, moon, cross, lightning bolt, v1.2). The four squiggle versions and `other_shapes` share spots, sizes and
  colours.
- **Objects-VQA:** count apple / cat / dog / car (Noto emoji). Versions `clean`, `random_objects` (tree, key, guitar,
  ...), `lookalikes` (tomato/peach/cherries, tiger/lion/hamster, wolf/fox/bear, bus/truck/tractor), `text_traps`
  (`cat: 4`, `3 dogs`), `everything` (union). Versions do **not** share distractor spots. **Scene 201** (answer apple
  1, cat 2, dog 2, car 1) is the example used in the block diagram and the reports.
- **Lines-VQA:** "follow the line": 4 dots A-D, 8 numbered boxes, the answer is a box (`box: 5`). Versions `clean`,
  `crossings_0/_2/_4/_8` (other lines cross the target that many times), `crossings_4_colored`. `rank_kept` marks
  images where "straight across" is the right answer (~70%). The models do not trace lines (they guess "straight
  across"), so Lines cannot test entanglement.

**Metadata schema.** Every generator writes `images/<prefix>_<scene:04d>_<version>.png`, `metadata.csv` (one row per
image: `image_id, file_name, scene_id, version, difficulty, split, question, answer, count_<class>..., count_total,
num_distractors, objects`) and `dataset_info.json`. `objects` is a JSON list of every object (`role`
target/distractor, `shape`, `subtype`, `center`, `radius`, `bbox`, ...). `difficulty` is the version's index.

**Scoring.** `scripts/vqa_scoring.py` (copy on the Hub too): exact match = every count right. Dataset auto-detected
from the id prefix. Sanity check: write the `answer` column back as predictions, every version must score 100%.

**Rules that must hold if anyone touches the datasets**

- Published data must not silently change. Each scene uses its own RNG, `default_rng([seed, scene_id, tag])` (tag 2 =
  hard, 3 = objects, 4 = lines). Never add, remove or reorder random draws in an existing stream; new content gets a
  new stream drawn after everything else.
- Study 3 and Part 1 are tied to the current images (the Part 1 code even pins the md5/sha256 of metadata and image
  bytes in `config.py`). Changing existing versions would invalidate both. Add new versions only on new streams.
- Labels must stay unambiguous to a human: a distractor is never a member of a target class, count claims in text
  traps are always false, wrong-colour shapes are never the target colour.
- `python scripts/validate_dataset.py --data data/<folder>` is the test suite for the data and must print
  `ALL CHECKS PASSED`.

## 4. Study 3: the accuracy-drop results (teammates; reports in `results/`)

Plan: `docs/ATML_Study3_Methodology_Predictions.pdf` (hypotheses H1-H8 and a floor rule, written before any run).
Code: github.com/zoyakhan51/clutter-vlm. Setup: Qwen3-VL-4B-Instruct (revision `ebb281ec`), 16-bit, greedy, Kaggle T4,
all 12,500 images. The plan started with the 2B model, but 2B scored 15% on clean Shapes, so the floor rule moved
everything to 4B. Each reply is prefilled with the first word of the answer format (`circle:`, `apple:`, `box:`).

**Qwen3-VL-4B exact-match accuracy (%)**

- Shapes: clean 45.0, squiggles 28.8, lookalikes 3.4, blobs 2.8
- Shapes Hard: clean 42.2, squiggles_2 36.4, _4 31.6, _16 30.4, text_traps 28.0, _8 26.0, other_shapes 17.4,
  wrong_color 8.4, lookalikes 3.2, everything 0.4
- Objects: clean 97.2, random_objects 90.0, text_traps 57.0, lookalikes 31.2, everything 12.6
- Lines: clean 91.8, crossings_4_colored 48.4, crossings_0 39.2, _2 38.0, _8 37.0, _4 36.2

**Verdicts (Qwen-4B).** H1 names and looks both matter. H2 "busy clutter" wins (-2.4 pts per doubling of curves). H3
every clutter hurts (all 21 drops > 0). H4 look-alikes over-count most (Shapes only). H5 broken shapes counted as
whole ~50%. H6 text copying supported, harm mixed. H7 opposite of prediction: the model guesses "straight across"
instead of tracing. H8 colour helps (+12.2 pts).

**Other models.** Study 3b (InternVL3.5-4B, Molmo2-4B, same images): clean to lookalikes is InternVL 66 to 0.2 / 65 to
0.2 / 71 to 3 and Molmo 97 to 9 / 98 to 4 / 99 to 19 (Shapes / Hard / Objects). Gemma 4 E4B clean: 80.6 / 81.2 / 87.6 /
98.6 (Shapes / Hard / Objects / Lines). Qwen3-VL-8B is weaker on clean than 4B on Shapes and Hard (36.0 / 24.0).

**Consequence.** The behavioural half of the hypothesis holds strongly. Qwen-4B's clean Shapes accuracy (42-45%) is a
floor problem for anything that measures answers, so **Objects-VQA is the main testbed** (97% clean for Qwen-4B).

## 5. Part 1: showing the entanglement (done)

### 5.1 Idea

Qwen3-VL cuts each 512 x 512 picture into 256 squares (16 x 16 grid, 32 x 32 px each) and writes a vector ("notes",
hidden state) per square at every layer. A square whose pixels are identical in the clean and cluttered version of a
scene would have identical notes without a leak; any change is leaked clutter (the operational definition of
entanglement). The vision encoder uses full attention in all blocks, so *some* leak is guaranteed. What counts is
whether the leak carries clutter information (probe) and whether it causes errors (swap).

**Definitions.** Square = one LLM image token = 32 x 32 px; token k = row k // 16, col k % 16. Untouched (U) = all
pixels byte-identical to the clean picture. Object (O) = untouched and overlapping a target bbox. Background (G) =
the other untouched squares. Clutter (K) = any pixel differs. Hand-over = the vision part's output going into the
language model (for Qwen: merger output plus three DeepStack sets).

### 5.2 Tests

1. **Leak**: 1 - cosine between clean and cluttered notes of each untouched square, at every layer.
2. **Probe 1**: can a linear probe tell clean from cluttered notes of the same object (5-fold CV grouped by scene)?
   Must be exactly 50% at the patch embedding. Background notes as control. **Probe 2** names the clutter version from
   the *change* in the notes.
3. **Link**: logistic regression of a right answer on the hand-over leak of object squares, with version, clutter
   squares and number of targets held fixed, clustered by scene.
4. **Swap** (activation patching): answer each cluttered image again with the image-token notes **frozen at every LLM
   layer** to the clean or cluttered picture's values by part. Runs: A (all cluttered, must equal the plain cluttered
   answer), B (untouched squares clean), C (clutter squares clean), D (all clean, must equal the plain clean answer),
   B_obj, B_bg (only object or only background squares clean), B_noise (untouched moved as far as the leak but in a
   random direction), B_hand / C_hand (hand-over only, the LLM recomputes), cut_L (untouched clean at layer L only; a
   sweep over L). Measures: exact match and teacher-forced log-probability of the correct answer.

**Decision rules, fixed on 2026-11-08 before any data and never changed.** 95% ranges, 10,000 bootstrap resamples
over scenes. Primary test (Qwen-4B, Objects, four cluttered versions pooled): *there* = probe 1 on object notes at
the hand-over above 50%; *matters* = accuracy B - A above 0.

**Built-in checks** (every one must hold before reading any result): grid [1,32,32]; one-pixel map test; PNG untouched
== processor untouched; patch-embedding leak exactly 0; two clean copies identical at every layer; probe 1 = 50% at
the patch embedding; A == plain cluttered and D == plain clean (answers and logits); accuracies match Study 3; no
NaN/inf; parse rate; greedy path == gold agrees with the scorer. Health reports: `analysis/checks/`.

### 5.3 Results (all numbers from `analysis/stats/` and the two PDFs)

| | Qwen3-VL-4B (main) | Qwen3-VL-8B | Gemma 4 E4B |
|---|---|---|---|
| probe 1, object notes at hand-over | 99.2% [99.0, 99.4] | 97.9% | 97.1% [96.8, 97.4] |
| B - A pooled (pts) | 28.6 [26.2, 30.9] | 27.5 [25.4, 29.6] | 20.3 [17.7, 22.8] |
| (B - A)/(D - A) | 57.5% [53.5, 61.5] | 67.9% | 51.5% [46.3, 56.5] |
| B_obj - A (pts) | 2.4 | 0.4 | -1.9 |
| B_bg - A (pts) | 21.0 | 21.1 | 18.1 |
| link coefficient (log odds per SD of leak) | -0.46 [-0.67, -0.25] | -0.57 [-0.87, -0.27] | -0.45 [-0.65, -0.26] |

Both primary rules are met on all three models (*there* yes, *matters* yes, replicated). The 4B and 8B numbers come
from `analysis/stats/`; the Gemma numbers come from `results/gemma4e4b_objects_full_results.md.pdf`.

**Headline.** Clutter changes what the model stores in image squares whose pixels did not change, and restoring those
squares recovers 50-70% of the lost accuracy. **But the recovery comes from plain background squares, not from the
object squares** (B_obj is about 0, B_bg is almost all of B). So the honest wording is "clutter corrupts what the model
stores in the background tokens", not "clutter leaks into the object notes". This holds on all 3 models.

Further findings (Qwen-4B unless said):

- Per version, Objects 4B (B - A / C - A / D - A, pts): random_objects 8.2 / -3.4 / 7.4, lookalikes 52.4 / 1.8 / 66.2,
  text_traps 17.6 / 12.2 / 40.6, everything 36.2 / 10.0 / 84.8. Shapes B - A 30.6, Hard 15.4 (B_obj about 0 and B_bg
  about B on all three datasets).
- Gemma per version (B - A / C - A / D - A): random_objects 0.2 / -10.0 / 3.8, lookalikes 20.4 / -9.4 / 32.8,
  text_traps 22.6 / 27.4 / 45.0, everything 38.0 / 7.0 / 76.2. **For Gemma's text traps, restoring the clutter squares
  alone (C) helps more than restoring the untouched ones (B)**: the text harm sits in the text pixels themselves, as
  well as in the leak. Restoring only clutter squares of look-alikes makes things worse (C - A = -9.4).
- **The harmful leak is written inside the language model, not at the hand-over.** For Qwen-4B on Objects, B_hand (clean
  notes only at the hand-over, the LLM recomputes) is about 0 (log-prob gain -0.13), except text_traps (+12.8 pts).
  The cut_L sweep (clean untouched notes at one LLM layer only, log-prob gain) peaks at LLM layers 16-20:
  L = 2/4/6/8/10/12/16/20/24/28 gives -0.50/-0.09/-0.24/-0.32/-0.17/0.26/3.09/2.50/0.84/0.56. Early layers 2-10 are
  slightly negative.
- **Leak is largest next to clutter.** Hand-over leak of Qwen-4B object squares (x1000) by distance to the nearest
  clutter square (1/2/3/4-5/6+ squares): 546/318/222/180/142. Gemma: 492/215/126/93/63 (falls faster).
- **The leak is linked to errors.** Odds ratio of a right answer per SD of leak: 0.63 [0.51, 0.78] (4B), 0.57 [0.42,
  0.76] (8B), 0.64 (Gemma). For Gemma on text traps and everything, wrong answers had clearly more leak than right ones
  (27.0 vs 18.6 and 50.4 vs 36.6 mean x1000).
- **Probe 2** (which clutter version, from the change) reaches 99.7% at the hand-over for Qwen-4B (chance 25%), 98.8%
  for Gemma.
- **The probe is near ceiling everywhere** (background notes 99.9%), so "there" is an easy bar. Do not oversell it; the
  swap result is the strong evidence.
- Random objects barely hurt Gemma (A 87.2 vs clean 91.0), so there is little to recover there.
- B_noise (moving the untouched notes the same distance in a random direction) gives only +4.7 pts on Qwen-4B, so the
  direction of the leak matters, not just its size.

### 5.4 Caveats to carry forward

- The 8B and Gemma runs used the **short** swap row set (A, B, C, D, B_obj, B_bg): no B_hand, no cut_L, no B_noise. The
  4B swap on Shapes and Hard also lacks B_hand and cut_L (only Objects has the full row set). Gemma has no layer sweep,
  so nothing is known about *where* inside Gemma the harmful leak is written.
- **Gemma reads a different picture.** Gemma wants 768 px, so the code enlarges the PNG by exactly 1.5x by repeating
  pixels (every 32 px square becomes a 48 px block; Gemma's own resizing would blur across squares and make untouched
  squares look touched). Its accuracies therefore differ from Gemma's Study 3 numbers (clean 91.0 vs 87.6, random 87.2
  vs 80.2, lookalikes 58.2 vs 58.8, text_traps 46.0 vs 43.0, everything 14.8 vs 15.8). Gemma has 3 x 3 patches of 16
  px per square (Qwen 2 x 2), 42 LLM layers (Qwen-4B 36), and no DeepStack, so its hand-over is just the projected
  squares (`embed_vision`) and the `leak_deep` arrays are empty. Gemma's swap also freezes its extra per-layer input
  (`per_layer_input`), which Gemma builds from each token's starting notes and which would otherwise carry the
  cluttered picture back in past the swap.
- Probe 1 and the notes were saved at a fixed set of LLM layers only: 3, 6, 8, 12, 18, 24, 30, 36 (Qwen). Layer 16
  (the best sweep layer) was not saved as notes; only the swap sweep covers it.
- One of the hard-set effect tables printed a divide-by-zero warning: the (B - A)/(D - A) range is nan when D - A = 0
  in some resamples. Harmless. The same ratio for Gemma random_objects is meaningless (clean gap only 3.8 pts).
- The Gemma PDF is an export of Zoya's analysis notebook; it has no raw `.csv` copy in `analysis/stats/`.

## 6. Part 1 code (this repo)

Package `tangle` in `src/tangle/`, CPU tests in `tests/`, the Kaggle launcher in `kaggle/kernel/`. Install with
`pip install -e .`. Everything model-specific is pinned in `config.py` (the single source of truth: pinned model
revisions, dataset hashes, swap rows, layers, run order).

| File | Purpose |
|---|---|
| `config.py` | pinned models (`qwen4b`, `qwen8b`, `gemma4e4b`), dataset hashes and prefills, `SWAP` row definitions, layers, run order |
| `paths.py` | paths with `TANGLE_DATA/RESULTS/MODELS/ANALYSIS` env overrides |
| `data.py` | scenes, masks (untouched / object / background / clutter), patch-to-square map |
| `model.py` | loads the model; builds the inputs exactly like Study 3 (image before the question, `enable_thinking=False`, prefill appended, float16, greedy, 64 new tokens) |
| `hooks.py` | `Recorder` (saves notes) and `Surgery` (freezes notes per layer) |
| `notes.py`, `swap.py` | the GPU workers: one chunk file per 20 scenes, skip existing chunks, stop at the deadline |
| `fetch.py` | datasets from the HF zips (checked against the pinned md5/sha256), models by pinned revision |
| `run_all.py`, `main.py` | Kaggle orchestrator (one subprocess per step, one worker per GPU) and entry point |
| `analysis/` | `checks` (run health report), `effects` (swap test + primary rule), `probe`, `leak`, `link`, `common` |

Run the analyses on a downloaded results folder: `python -m tangle.analysis.checks <results>`, and
`python -m tangle.analysis.effects|probe|leak|link <results> --model qwen4b --dataset objects`. Outputs go to
`analysis/stats/` (tables as `.md` and `.csv`) and `analysis/figures/` (PNG).

**Local tests:** `python -X utf8 -m pytest -p no:warnings` in a venv with CPU torch 2.11 and transformers 5.22.1. They
use the real processor files and a tiny random Qwen3-VL / Gemma 4. A normal laptop cannot load the real models.

**Hard-won lessons**

- Batch position changes floating-point rounding. On CPU, two identical pictures in one batch differ by ~1e-7. So the
  notes pass runs **one picture per pass**; cut_L rows copy the cluttered row's notes exactly before layer L; the A/D
  logit checks use a tolerance. On the Kaggle T4 the GPU turned out exact (differences 0.0).
- In transformers 5 a fresh model builds its language part in the config dtype (bfloat16); `model.load` therefore
  asserts every weight has the requested dtype (float16).
- A model split over two GPUs (8B, Gemma) needs every recorded note moved to the first GPU (`Recorder` does it).
- Swap answers are scored with `scripts/vqa_scoring.py`, so `scripts/` must be on `PYTHONPATH` (pytest config and the
  Kaggle `run.py` set it).

## 7. Running on Kaggle

- GPU quota: 30 GPU hours per week per account (T4 x2), resets Saturday 00:00 UTC. Check with `kaggle quota`.
- Measured cost: full Qwen-4B run 9.94 GPU h; full Qwen-8B (main swap rows) about 6 h; Gemma needs a similar order
  (the Gemma README section warns it can pass the 12 h limit and shows how to resume).
- `kaggle/kernel/run.py` clones the repo at a pinned `COMMIT`, asserts `HEAD == COMMIT`, installs
  `transformers==5.22.1`, writes `environment.json` and runs a `MODE`: `probe` (2 scenes), `smoke` (10 scenes),
  `full4b`, `full8b`, and (Zoya's addition) `probegemma`, `smokegemma`, `fullgemma`. A notebook can also set `TANGLE_MODE`,
  `TANGLE_COMMIT`, `TANGLE_REPO` and `TANGLE_RESUME` as environment variables (see the Gemma section of `README.md`).
- Secrets: `HF_TOKEN` (read access to the datasets). The repo is public, so no GitHub token is needed.
- **Secrets only reach versions started in the browser editor** (Save Version, then Save & Run All). Versions started
  with `kaggle kernels push` fail on `get_secret` (HTTP 400); the push only uploads code.
- A partial run resumes when its results folder is attached as a private dataset (`tangle-partial`).
- Every run goes through the health check (`analysis.checks`) before any number is read. `runs/` (raw Kaggle output) is
  never committed and never edited; `analysis/checks/` keeps the health reports.
- Mohid's own kernel is `infernalfishy/clutter-entanglement`; Zoya runs her own notebook against her fork.

## 8. Repository map

- `scripts/`: all dataset Python (they import each other by module name, keep them in one folder).
- `data/`: the 4 built datasets (gitignored; Hugging Face is the reference). Rebuild with `scripts/generate_*.py`.
- `docs/`: `ATML_Study3_Methodology_Predictions.pdf` and `guides/` (one teammate guide per dataset).
- `results/`: result reports from teammates: Study 3, Study 3b, the 8B trial, Study 3 on Qwen-8B and Gemma 4, and the
  Gemma 4 entanglement replication (`gemma4e4b_objects_full_results.md.pdf`).
- `assets/`: Noto emoji font and licence (Objects generator needs it) and `preview.png`.
- `src/tangle/`, `tests/`, `kaggle/kernel/`: Part 1 code.
- `analysis/checks/`, `analysis/stats/`, `analysis/figures/`: Part 1 outputs.
- Repo root: the two proposal PDFs, the Part 1 report PDF, `README.md`, this file, `requirements.txt`, `pyproject.toml`.
- Not in git: `data/`, `runs/` (raw Kaggle outputs, including the saved notes), `cache/`.

## 9. Working agreements

- **Code style** (Mohid wants simple, human-looking code): no spaces after commas or after colons in dict literals
  (`f(a,b)`, `{"a":1}`); named colours in plots; no `try`/`except`; one summary print per step; functions only when
  reused; all imports at the top, one per line. Comments sparse and lowercase, `-ing` form for actions, no
  dashes/commas/slashes, no full stop at the end. Every function gets a short plain docstring under the same rules.
  Commit messages short and plain. (Zoya's Gemma commit follows this except for one `try`/`except` in
  `kaggle/kernel/run.py` around the optional GitHub secret.)
- **Every built-in check must pass before any result is read**, and the decision rules never change after data. Mohid:
  "I can't afford mistakes."
- **The repo is public** (since 2026-11-09). Anything committed is public at once: no tokens, no private data. The
  Hugging Face datasets stay private. Never commit `runs/`, `data/` or `cache/`.
- Ask Mohid before outward-facing actions (uploading to Hugging Face, changing published data).
- Explanations in chat: short, plain words. Reports and documents for the professor: normal academic language, the
  standard terms of the field, each defined once, one finding per section, figure titles that state the takeaway.
- The proposal PDFs, the Part 1 report and the diagrams were designed as visual pages and exported to PDF; Mohid holds
  the editable design files and the plain-language explainer pages ("Is the Clutter Tangled In?", "Untangling the
  Clutter"). Ask him to share them from the page's Share menu.

## 10. What is next

### 10.1 Part 2: untangle with a partitioned autoencoder (RQ3). Started 2026-12-03.

Everything for Part 2 lives in `part2/` (its README lists the stages and their status). The plan is Maryam's v2
(`part2/docs/plan_v2.docx`), approved by the team without changes; the professor's review is pending. The decision
rules, the gates and every detail v2 left open were frozen in `part2/RULES.md` on 2026-12-03, before any Part 2 data.
Changes are allowed only before the final test and are logged there.

In short: a partitioned SAE (TopK task block, ReLU + L1 clutter block) is trained on pairs of the same image token in
a cluttered image and its clean twin, at the residual entering LLM layer 16 of Qwen3-VL-4B, on Objects-VQA. The
clutter block learns to predict the leak h_x − h_c, which is exactly the edit used at test time (h′ = h − the
predicted leak of the switched-off slots). The edit covers all 256 image tokens. Two gates stop the work early if a
one-layer edit cannot help (G1, from a ceiling run) or if even an MLP denoiser cannot help (G2). The final test is a
5-fold cross-fit over the 425 scenes outside validation (`part2/folds.csv`, 1,700 cluttered images); success is a
95% range of gap closed above 0, and the SAE must beat a norm-matched random edit.

Code: package `untangle` in `part2/src/untangle/`, which imports the shared parts from Part 1's `tangle` package
(Part 1's code is not changed). Tests in `part2/tests/` share the tiny-model fixtures in the root `conftest.py`. Kaggle
runs use the Part 1 kernel (same pinned environment) with the launcher in `part2/kaggle/`; each GPU stage runs as a
2-scene probe first, then in full.

**Stage 1 done (2026-12-04, Kaggle version 12, 2.0 GPU h, every check passes; `part2/analysis/stats/ceiling_qwen4b_objects.md`).**
Clean notes given at layer 16 only to all 256 image tokens (`cut16_all`) reach 96.9% against A 47.5% and D 97.2%:
99.3% of the gap, every version back to the clean level (text traps included). Untouched squares only (`cut16_U`)
give 35.8% of the gap; layer 20 all tokens 62.0%, untouched only 28.0%. So a perfect per-token edit at layer 16 can
close the whole gap, and at one layer most of it comes from the clutter squares themselves. Gate G1 passes on
validation (+50.0 [44.7, 55.3] points). The run reproduces Part 1: plain answers equal on 100% (clean) and 99.55%
(cluttered) of images, `cut16_U` log-prob gain 3.090 nats as in Part 1.

**Stage 2 done (2026-12-04, Kaggle version 18, 0.8 GPU h, every check passes; `part2/analysis/stats/editors_qwen4b_objects.md`).**
Activations at layers 16 and 20 were recorded for all 500 scenes (one picture per pass); three cheap editors were
fitted on the 350 training scenes (448,000 token pairs) to predict the leak from the cluttered notes alone, and put
into the model at layer 16 on the 75 validation scenes (300 cluttered, 75 clean pictures). Pooled accuracy: A 48.3%,
oracle (clean notes) 98.3%, ablate to the clean mean (k = 1) 41.0% (−7.3 points), reduced-rank ridge (rank 16)
52.7% (+4.3 [1.3, 7.3]), **MLP denoiser 84.0% (+35.7 [29.7, 41.7], 70.9% of the gap)**, a random edit of the
MLP's size 46.3% (−2.0 [−5.7, 1.7]; log p +1.31 nats). MLP share of the gap per version: everything 62.7%,
look-alikes 69.2%, text traps 88.5% (random objects has little to win). No editor hurts clean pictures except the
ablation (−4.0). **Gate G2 passes** (log p +5.88 [5.02, 6.74] nats), so the SAE stage goes ahead. Readings: the leak
can be predicted from the cluttered notes alone, but not by a low-rank linear map; no editor was quiet on clean
tokens, so each family's quietest setting was taken (rule 9.4). Two health-check changes were made on 2026-12-04
before any result was read, both logged in `part2/RULES.md`: an offline-edit tolerance that GPU batch rounding (about
1% of the notes' size) could never meet was split into an exact hook check plus an input check, and when that input
check failed on 1 of 100 pictures (3.6%, median 0.7%) it was replaced by an exact check that the oracle row equals the
stage-1 `cut16_all` row in log-probability on all 300 pictures.

**Stage 3 done (2026-12-05, Kaggle version 22, 5.0 GPU h, every check passes; `part2/analysis/stats/sweep_qwen4b_objects.md`).**
Six partitioned SAEs (128 or 256 clutter slots × λ₁ 3e-4, 1e-3, 3e-3) and two plain TopK SAEs (4,096 and 8,192 slots)
were trained at layer 16 on the 350 training scenes. Only the two λ₁ = 3e-3 settings were quiet on clean tokens; of
these, 256 clutter slots had the lower validation leak loss (best epoch 41). Its clutter block explains 44% / 24% /
48% of the leak on object / background / clutter squares, a clutter slot is active on 38% of clean tokens, and 44%
of the task slots are dead. The same setting trained at layer 20 stopped after 6 epochs and is not quiet. All 256
clutter slots fire more on cluttered tokens; the attribution ranking agrees with direct ablation of the top 16
(Spearman 0.84 at layer 16, 0.99 at layer 20). The sweep (k = 1, 4, 16, 64, all × α = 0, 0.5, −0.5 × layers 16, 20 on
the validation scenes) chose **layer 16, every clutter slot, α = −0.5**: 70.7% against A 48.3% (+22.3 [17.0, 27.7]
points, 44.4% of the gap; log p +4.19 [3.41, 4.98] nats). Per version: everything +44.0 points (49% of the gap),
look-alikes +17.3 (25%), text traps +25.3 (73%), random objects +2.7. Clean pictures 98.7% → 100%. For comparison on
the same pictures: ridge +4.3, MLP denoiser +35.7. The edit the SAE was trained for (α = 0, every clutter slot) gives
only +8.0; removing it 1.5 times gives +22.3, so the clutter block most likely under-predicts the leak (the L1
penalty shrinks the codes). α = −0.5 is the end of the swept grid; the grid was not widened. The settings are frozen
in `part2/RULES.md` section 10 and `FROZEN` in `part2/src/untangle/config.py`; three details the rules had not
foreseen for k = all were settled in the change log before any stage 4 code (no random-slot row, since it would equal
the SAE row; the plain SAE switches off its top 256 features; the linear editors and the MLP keep their stage 2
settings).

**Stage 4 done (2026-12-05, Kaggle version 26, 6.2 GPU h, every check passes; `part2/analysis/stats/test_qwen4b_objects.md`).**
The test was run once with the frozen settings: 5 folds over the 425 scenes outside validation, each fold's editors
trained again on the other 340 scenes, so all 1,700 cluttered and 425 clean pictures were edited by editors that never
saw their scene. Every check passed before any result was read: each fold's SAE is quiet (clean edit 1.02 to 1.06,
limit 1.364), the oracle row equals stage 1's `cut16_all` exactly on all 1,700 pictures, the hook is exact, plain
answers equal Part 1 on 100% (clean) and 99.65% (cluttered) of pictures. The analysis script was written before the
run. Pooled over the four cluttered versions: A 47.4%, oracle 96.6%, **partitioned SAE edit 65.7% (+18.4 [16.1, 20.7]
points, gap closed 37.0 [33.0, 41.1]%) -> primary test: success.** Required comparison: SAE minus the norm-matched
random edit +18.4 [16.2, 20.5] points (the random edit itself is 47.4%, +0.0). SAE minus ablation (`lin_a`) +26.1,
minus ridge (`lin_b`, 52.7%) +13.0, minus the plain SAE (44.2%, −3.2 against A) +21.5; all ranges above 0. Outcome
table (RULES section 5): **sparse clutter slots untangle the clutter; RQ3: yes.** The MLP denoiser does better
(84.1%, 74.1% of the gap; SAE minus MLP −18.4). Clean pictures hold: 96.9% → 97.9% (drop −0.9 [−1.9, −0.2]). Share of
the gap per version: text traps 81.7%, everything 33.6%, look-alikes 15.4%, random objects 18.8% (range across 0;
A already 89.4%), the reverse of the prediction that look-alikes gain most and text traps least. Official 75-scene
test split alone: 64.7% against A 52.0%, 26.4 [14.5, 37.1]%. Per fold 33.7% to 42.6%. Mechanism: the SAE edit
removes 40% / 20% / 33% of the leak on object / background / clutter squares (MLP 56% / 39% / 51%); restricted to the
untouched squares it gives only +0.9 points (5.4% of what `cut16_U` reaches), so its gain comes from the clutter
squares and the background leak that Part 1 found harmful is mostly left in place; probe 2 still names the version
from the edited change 99.9% of the time (MLP 98.4%); a clutter slot is active on 36% to 39% of clean tokens.
Caveats: α = −0.5 is the end of the stage 3 grid; 40% to 48% of task slots are dead per fold; one model, one dataset.
Stage 5 (the write-up) and stage 6 (optional runs) come next.

### 10.2 Smaller open items

- Run Part 1 extras if wanted: the Gemma layer sweep (cut_L, B_hand) and Gemma on Shapes / Hard (code exists, not run).
- Update the "Is the Clutter Tangled In?" explainer page (still the pre-results plan) or point it to the Part 1 report.
- Fold the Gemma replication into the Part 1 report (the 8-page report only covers the two Qwen models) once someone
  has time; the numbers are in section 5.3.
- Final deliverables (course report, presentation): ask Mohid for the course deadlines and format; they are not
  recorded here.
- The Part 1 report PDF and the proposal PDFs carry the teammates' student IDs and are public in this repo (Mohid's
  decision, 2026-11-09).

## 11. Timeline

- **Before 2026-11-04:** exploratory work on research gaps, and Studies 1 and 2 (before this repo; Study 3 reuses their model).
- **2026-11-04:** Shapes-VQA, Shapes-VQA Hard v1.0 and Objects-VQA built and uploaded; Hard v1.1 added `squiggles_2..16`
  (a teammate asked for squiggle complexity).
- **2026-11-05:** Lines-VQA built; Hard v1.2 added `other_shapes` after reviewing the Study 3 plan (for H1.3).
- **2026-11-06/07:** Study 3 runs by the teammates; repo reorganised into `scripts/ data/ docs/ results/`; Study 3
  results reviewed; the next phase was split into Part 1 (entanglement) and Part 2 (SAE); block diagram and 5-page
  project description made and exported.
- **2026-11-08:** 2-page project description (the course wanted 2 pages); the repo became a git repo; Part 1 plan approved,
  code built, CPU tests pass; Kaggle probe run (2 scenes, passed every check, GPU exact) and smoke run (10 scenes per
  dataset, 8B notes crashed on the two-GPU split and was fixed in `d7ce899`).
- **2026-11-09:** full Qwen-4B run (9.94 GPU h) and full Qwen-8B run (~6 h) done; every check holds; analysis done
  (entanglement shown, via background tokens, replicated); Part 1 report made and exported; the repo made public; Zoya
  added Gemma 4 E4B (commits `76e26a3`, `a824c75` in her fork) and ran the Objects replication.
- **2026-11-24:** Zoya's Gemma results exported as `gemma4e4b_objects_full_results.md.pdf`.
- **2026-11-27:** Gemma code (fast-forwarded from Zoya's fork), the Part 1 statistics, figures, health reports, report PDF
  and the Gemma results committed; this file written.
- **2026-12-01:** Maryam's Part 2 plan reviewed against the Part 1 code and raw swap rows; v2 written with six fixes.
- **2026-12-03:** v2 approved by the team; the `part2/` folder, the frozen rules and the cross-fit folds committed.
  The course deadline is more than a month away (the exact date is still not recorded).
- **2026-12-04:** Part 2 stage 1 (ceiling run) done on Kaggle; gate G1 passes. Stage 2 (activations, cheap editors)
  done after two probes; the MLP denoiser closes 71% of the gap on validation and gate G2 passes.
- **2026-12-05:** Part 2 stage 3 (SAEs, slot ranking, sweep) done on Kaggle after one probe; the partitioned SAE edit
  at layer 16 closes 44% of the gap on validation; the settings are frozen before the test. The final test (stage 4,
  5-fold cross-fit, 1,700 cluttered pictures) then ran once: every check passes, the SAE edit closes 37.0 [33.0, 41.1]%
  of the gap and beats the random, linear and plain-SAE edits, so RQ3 is answered yes.

- **2026-12-08 to 2026-12-20 (Zoya, fork branch `gemma-part2`):** Part 2 replicated on Gemma 4 E4B. Stage 1a layer
  sweep picks layer 16 (99% of the gap), stage 1 ceiling: G1 passes (`cut16_all` 98.5% of the gap, `cut24_all` equals
  A as layers 24 to 41 reuse keys and values). Stage 2: G2 passes (MLP +24.3 points on validation). Stage 3: the same
  settings as Qwen are chosen (part256_0.003, layer 16, k = all, α = −0.5; 62% of the gap on validation), frozen in
  commit 8332440. Stage 4, run once (Kaggle notebook5e1c49163e, 11.05 h): every check passes; the SAE edit closes
  64.2 [58.2, 70.2]% of the gap, +22.8 points over the random edit, level with the MLP (77.0% vs 77.1%); by version
  text traps 88%, everything 67%, look-alikes 37%. The clean check (drop's range below 2 points) fails: −1.9
  [0.2, 3.8] points. Kaggle notebooks: sweep 7116db1b36, ceiling 948893db4a (analysis e35548d511), editors
  abf1b8ee1c (analysis 55ddbe487e), SAE d1d8f259c3 (analysis fe6439681e), test 5e1c49163e (analysis 168daf6c11).
Commit history of the repo (oldest first): `fbc26a1` datasets, study reports and the study code; `a48b607` probe run
pinned; `235b679` health report tool; `9f8933b` smoke run pinned; `d7ce899` two-GPU fix and 8B swap rows;
`bdb8be5` full 4B run pinned; `c5be1c6` full 8B run pinned; `76e26a3` and `a824c75` Gemma 4 support (Zoya);
`4d67d20` statistics, figures and health reports; `26bc7f4` Part 1 report and Gemma results.

## 12. Model facts (from the Hub configs and the code)

- **Qwen3-VL-4B-Instruct** (main): vision encoder 24 blocks, hidden 1024, patch 16, spatial merge 2 x 2,
  `out_hidden_size` 2560; DeepStack takes features from vision layers 5, 11, 17 and adds them to the image tokens in the
  first LLM layers; LLM 36 layers, hidden 2560. A 512 x 512 image gives `image_grid_thw` = [1, 32, 32], 1,024 patches,
  **256 image tokens**, each a 32 x 32 px square. Revision `ebb281ec70b05090aa6165b016eac8ec08e71b17`.
- **Qwen3-VL-8B-Instruct:** revision `0c351dd01ed87e9c1b53cbc748cba10e6187ff3b`, split over both T4s.
- **Gemma 4 E4B-it:** `google/gemma-4-E4B-it`, revision `4ecc2ba63bcac23ba4a767fc87025b1450f84c9c`, 42 LLM layers,
  split over both T4s, 768 px input, 3 x 3 patches per square, no DeepStack (details in section 5.4).
- If the image comes before the question in the prompt, image-token states are question-independent under causal
  attention. Study 3's prompt order is image first, and Part 1 keeps it.
- Vision patch p sits at 16 px cell (2*(t//16)+(p%4)//2, 2*(t%16)+(p%4)%2) with t = p // 4 (Qwen;
  `data.patch_cells`, tested against the processor).

## 13. Glossary

- **Scene / version:** one layout of targets; the same layout drawn with different clutter.
- **Entanglement:** clutter information present in the representation of image regions that contain no clutter.
- **Notes / hidden state / activation:** the vector the model holds for one image square at one layer.
- **Leak:** 1 - cosine similarity between the clean and cluttered notes of an untouched square.
- **Hand-over (interface):** the point where the vision part's output enters the language model.
- **Activation patching (swap):** replacing some notes of one run with those of another run and re-measuring the answer.
- **Gap closed:** (accuracy after fix - cluttered accuracy) / (clean accuracy - cluttered accuracy).
- **SAE:** sparse autoencoder; learns a large dictionary of sparsely active features from hidden states.
- **Exact match:** every count in the answer is right.
