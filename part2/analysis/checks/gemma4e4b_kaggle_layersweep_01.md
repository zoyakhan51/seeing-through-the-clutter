# Part 2 run checks: /kaggle/working/results

- mode layersweep, commit 4cfcf4f601, gpus Tesla T4, 580.178.04, 15360 MiB
Tesla T4, 580.178.04, 15360 MiB
- packages: accelerate                            1.15.0
huggingface_hub                       1.33.0
numpy                                 2.1.3
pillow                                13.0.0
safetensors                           0.8.0
tokenizers                            0.23.3
torch                                 2.11.0+cu130
torchvision                           0.26.0+cu130
transformers                          5.22.1

| step | exit codes | minutes | chunks |
|---|---|---|---|
| fetch data | [0] | 0.09 |  |
| fetch gemma4e4b | [0] | 1.27 |  |
| layersweep | [0] | 78.28 | 25/25 |

## Ceiling gemma4e4b objects layer sweep: 300 cluttered images
- largest logit gap A vs plain cluttered (must be 0): 0.0
- largest logit gap D vs plain clean (must be 0): 0.0
- A answers equal plain cluttered answers: 100.00%
- D answers equal plain clean answers: 100.00%
- parsed answers: 100.00%
- non finite log probabilities (must be 0): 0
- answers that hit the 64 token cap: 0
- greedy path equals gold agrees with the scorer (plain rows): 99.83%

- largest logit gap cut24_all vs plain cluttered (must be 0, shared keys and values): 0.0
- cut24_all answers equal plain cluttered answers: 100.00%

| version | images | clean % | cluttered % |
|---|---|---|---|
| random_objects | 75 | 89.3 | 88.0 |
| lookalikes | 75 | 89.3 | 49.3 |
| text_traps | 75 | 89.3 | 52.0 |
| everything | 75 | 89.3 | 20.0 |

## Verdict

- PASS: A equals plain cluttered
- PASS: D equals plain clean
- PASS: every answer parsed
- PASS: no non finite values
- PASS: cut24_all equals plain cluttered

**All checks pass.**

