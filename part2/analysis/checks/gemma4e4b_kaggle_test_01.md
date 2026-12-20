# Part 2 run checks: /kaggle/input/notebooks/saloya/notebook5e1c49163e/results

- mode test, commit 8332440cb8, gpus Tesla T4, 580.178.04, 15360 MiB
Tesla T4, 580.178.04, 15360 MiB
- packages: accelerate 1.15.0
huggingface_hub 1.33.0
numpy 2.1.3
pillow 13.0.0
safetensors 0.8.0
tokenizers 0.23.3
torch 2.11.0+cu130
torchvision 0.26.0+cu130
transformers 5.22.1

| step | exit codes | minutes | chunks |
|---|---|---|---|
| fetch data | [0] | 0.2 | |
| fetch gemma4e4b | [0] | 1.3 | |
| acts | [0] | 21.24 | 25/25 |
| crossfit | [0, 0] | 177.63 | 15/15 |
| mechanism | [0, 0] | 0.49 | 25/25 |
| test | [0] | 462.21 | 25/25 |

## Activations gemma4e4b objects: 500 scenes in 25 chunk files
- largest difference between two passes of the same clean picture (must be 0): 0.0
- non finite values at the edit layers (must be 0): 0

## Cross fit gemma4e4b objects: 15 of 15 jobs
- fold 0 cheap: 340 training scenes (435,200 pairs), 85 test scenes, 3.83 min, validation leak loss lin_a 0.4938, lin_b 0.2415, mlp 0.1827
- fold 0 partitioned: 340 training scenes (435,200 pairs), 85 test scenes, 27.95 min, 50 epochs, mean edit on clean validation tokens at alpha -0.5 1.979 (quiet below 2.485), clean tokens with a clutter slot active 47.6%, dead task slots 8.4%
- fold 0 plain: 340 training scenes (435,200 pairs), 85 test scenes, 37.53 min, 50 epochs, validation rebuild error 0.0879, mean edit on clean validation tokens 10.95
- fold 1 cheap: 340 training scenes (435,200 pairs), 85 test scenes, 4.16 min, validation leak loss lin_a 0.4927, lin_b 0.2417, mlp 0.1830
- fold 1 partitioned: 340 training scenes (435,200 pairs), 85 test scenes, 26.65 min, 50 epochs, mean edit on clean validation tokens at alpha -0.5 2.031 (quiet below 2.485), clean tokens with a clutter slot active 47.9%, dead task slots 8.2%
- fold 1 plain: 340 training scenes (435,200 pairs), 85 test scenes, 39.77 min, 50 epochs, validation rebuild error 0.0879, mean edit on clean validation tokens 11.97
- fold 2 cheap: 340 training scenes (435,200 pairs), 85 test scenes, 3.82 min, validation leak loss lin_a 0.4939, lin_b 0.2418, mlp 0.1834
- fold 2 partitioned: 340 training scenes (435,200 pairs), 85 test scenes, 28.18 min, 50 epochs, mean edit on clean validation tokens at alpha -0.5 2.086 (quiet below 2.485), clean tokens with a clutter slot active 49.3%, dead task slots 8.5%
- fold 2 plain: 340 training scenes (435,200 pairs), 85 test scenes, 37.42 min, 50 epochs, validation rebuild error 0.0878, mean edit on clean validation tokens 11.85
- fold 3 cheap: 340 training scenes (435,200 pairs), 85 test scenes, 4.15 min, validation leak loss lin_a 0.4923, lin_b 0.2408, mlp 0.1818
- fold 3 partitioned: 340 training scenes (435,200 pairs), 85 test scenes, 26.6 min, 50 epochs, mean edit on clean validation tokens at alpha -0.5 2.065 (quiet below 2.485), clean tokens with a clutter slot active 48.0%, dead task slots 8.3%
- fold 3 plain: 340 training scenes (435,200 pairs), 85 test scenes, 39.8 min, 50 epochs, validation rebuild error 0.0880, mean edit on clean validation tokens 11.44
- fold 4 cheap: 340 training scenes (435,200 pairs), 85 test scenes, 3.82 min, validation leak loss lin_a 0.4950, lin_b 0.2405, mlp 0.1819
- fold 4 partitioned: 340 training scenes (435,200 pairs), 85 test scenes, 28.25 min, 50 epochs, mean edit on clean validation tokens at alpha -0.5 1.954 (quiet below 2.485), clean tokens with a clutter slot active 46.1%, dead task slots 9.0%
- fold 4 plain: 340 training scenes (435,200 pairs), 85 test scenes, 37.57 min, 50 epochs, validation rebuild error 0.0880, mean edit on clean validation tokens 10.78

## Mechanism gemma4e4b objects: 1700 cluttered and 425 clean pictures
- every leak and clean activity value is finite: True

## Evaluation test on gemma4e4b objects: 2125 pictures
- largest logit gap of the nothing row against its plain row (must be 0): 0.0
- nothing answers equal the plain answers: 100.00%
- parsed answers: 100.00%
- edit inside the model against the editor run outside it on the same notes, 760 rows: largest difference 0.00e+00 (must be 0)
- saved notes against the notes inside the batch: largest difference 1.65e-03, median 1.14e-03 (reported)
- edit from the saved notes against the edit inside the model: largest difference 3.55e-03 (reported)
- every difference is a share of the size of the notes
- the test edits 425 of the 425 recorded scenes outside validation, every picture and row once: True, every row with its scene's fold: True
- oracle answers equal the ceiling run's cut16_all answers: 100.00% of 1700 pictures
- oracle log p of the right answer against the ceiling run's cut16_all: largest difference 0.0 (must be 0)

## Verdict

- PASS: two passes of the same clean picture are identical
- PASS: no non finite activations
- PASS: every job of the cross fit finished
- PASS: no editor was trained on a scene it edits or on a validation scene
- PASS: every fold's autoencoder is quiet on clean tokens at the chosen alpha before the test
- PASS: every number of the cross fit is finite
- PASS: every mechanism value is finite
- PASS: nothing removed equals the plain row
- PASS: every answer parsed
- PASS: the edit inside the model is the editor's own output
- PASS: the test edits every scene outside validation once with its own fold's editors
- PASS: oracle matches the ceiling row on at least 99% of pictures
- PASS: the hook acts at layer 16 on the image tokens: oracle log p equals the ceiling row exactly

**All checks pass.**
