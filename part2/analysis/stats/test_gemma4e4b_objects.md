# The test: gemma4e4b on objects

1700 cluttered and 425 clean pictures from 425 scenes, every scene outside validation edited once by editors trained on the other 4 folds. A is the plain cluttered picture and D the plain clean one. Ranges: 95%, 10,000 bootstrap resamples over scenes.

## Primary test (RULES section 2, fixed before any data)

Gap closed by the partitioned SAE edit (layer 16, every clutter slot, alpha -0.5), pooled over the four cluttered versions: **64.2 [58.2, 70.2]%** of the gap; accuracy 77.0 [74.3, 79.7]% against A 51.4 [48.9, 53.9]%. Success needs the range above 0: **success**.

## Required comparison and the outcome table (RULES sections 3 and 5)

| comparison | accuracy difference (points) | McNemar p | log p difference (nats) | range above 0 |
|---|---|---|---|---|
| sae minus sae_random | 22.8 [20.0, 25.6] | 2.7e-64 | 1.18 [1.00, 1.35] | yes |
| sae minus lin_a | 25.5 [22.5, 28.4] | 6.1e-70 | 2.92 [2.61, 3.24] | yes |
| sae minus lin_b | 22.7 [20.1, 25.4] | 2.6e-74 | 2.69 [2.40, 2.99] | yes |
| sae minus plain_sae | 36.7 [33.7, 39.7] | 1.7e-125 | 3.21 [2.91, 3.53] | yes |
| sae minus mlp | -0.1 [-2.1, 1.8] | 0.95 | 0.05 [-0.04, 0.14] | no |

Gap closed above 0: yes; beats the norm matched random edit: yes; beats both linear editors: yes; ceiling (oracle) clearly above A: yes.

**Reading: Sparse clutter slots untangle the clutter. RQ3: yes.**

## Share of the ceiling reached

- the all token edit against the oracle (clean notes on all 256 tokens at layer 16): 65.2 [59.5, 70.8]%
- the untouched only edit against stage 1's cut16_U on the same pictures: 26.4 [9.8, 40.8]% (cut16_U itself closes 29.6 [24.4, 34.9]% of the gap)

## Cluttered pictures, pooled (exact McNemar against A)

| run | accuracy % | minus A (points) | McNemar p | log p minus A (nats) | share of the gap % |
|---|---|---|---|---|---|
| nothing | 51.4 [48.9, 53.9] | 0.0 [0.0, 0.0] | 1 | 0.00 [0.00, 0.00] | 0.0 [0.0, 0.0] |
| oracle | 90.6 [88.2, 93.0] | 39.2 [36.4, 42.1] | 5e-156 | 3.40 [3.09, 3.72] | 98.4 [95.4, 101.5] |
| sae | 77.0 [74.3, 79.7] | 25.6 [22.6, 28.5] | 2e-71 | 2.79 [2.49, 3.11] | 64.2 [58.2, 70.2] |
| sae_random | 54.2 [51.6, 56.7] | 2.8 [0.3, 5.2] | 0.03 | 1.62 [1.38, 1.86] | 6.9 [0.8, 12.8] |
| sae_untouched | 54.5 [51.9, 57.3] | 3.1 [1.1, 5.2] | 0.0017 | 0.32 [0.17, 0.47] | 7.8 [2.7, 12.7] |
| mlp | 77.1 [74.3, 79.9] | 25.7 [22.6, 28.7] | 1.1e-72 | 2.74 [2.44, 3.06] | 64.5 [58.3, 70.6] |
| lin_a | 51.5 [49.1, 54.1] | 0.1 [-1.4, 1.7] | 0.94 | -0.13 [-0.22, -0.04] | 0.3 [-3.6, 4.1] |
| lin_b | 54.3 [51.8, 56.9] | 2.9 [0.5, 5.2] | 0.015 | 0.10 [-0.13, 0.33] | 7.2 [1.5, 12.9] |
| plain_sae | 40.3 [37.6, 43.0] | -11.1 [-13.8, -8.5] | 2.7e-20 | -0.42 [-0.64, -0.20] | -27.9 [-36.1, -20.5] |

## Cluttered pictures, everything (exact McNemar against A)

| run | accuracy % | minus A (points) | McNemar p | log p minus A (nats) | share of the gap % |
|---|---|---|---|---|---|
| nothing | 13.9 [10.6, 17.2] | 0.0 [0.0, 0.0] | 1 | 0.00 [0.00, 0.00] | 0.0 [0.0, 0.0] |
| oracle | 90.6 [87.8, 93.2] | 76.7 [72.5, 80.9] | 5e-91 | 7.67 [7.04, 8.34] | 99.1 [96.3, 102.1] |
| sae | 65.6 [60.9, 70.1] | 51.8 [46.6, 56.9] | 9.8e-55 | 6.68 [6.06, 7.35] | 66.9 [61.0, 72.5] |
| sae_random | 21.4 [17.6, 25.4] | 7.5 [3.3, 11.8] | 0.00063 | 4.12 [3.56, 4.69] | 9.7 [4.4, 14.8] |
| sae_untouched | 23.3 [19.3, 27.5] | 9.4 [5.4, 13.2] | 3.4e-06 | 1.44 [1.06, 1.82] | 12.2 [7.3, 16.9] |
| mlp | 66.8 [62.4, 71.3] | 52.9 [47.8, 58.1] | 6.6e-57 | 6.70 [6.07, 7.36] | 68.4 [62.6, 74.1] |
| lin_a | 15.1 [11.8, 18.6] | 1.2 [-1.4, 3.8] | 0.47 | -0.35 [-0.55, -0.15] | 1.5 [-1.9, 4.7] |
| lin_b | 20.2 [16.5, 24.2] | 6.4 [2.6, 10.4] | 0.0018 | 0.21 [-0.28, 0.70] | 8.2 [3.4, 13.1] |
| plain_sae | 13.9 [10.6, 17.2] | 0.0 [-3.8, 3.8] | 1 | 0.39 [-0.07, 0.84] | 0.0 [-5.0, 4.8] |

## Cluttered pictures, lookalikes (exact McNemar against A)

| run | accuracy % | minus A (points) | McNemar p | log p minus A (nats) | share of the gap % |
|---|---|---|---|---|---|
| nothing | 59.8 [55.1, 64.2] | 0.0 [0.0, 0.0] | 1 | 0.00 [0.00, 0.00] | 0.0 [0.0, 0.0] |
| oracle | 91.3 [88.5, 93.9] | 31.5 [26.4, 36.7] | 6.3e-29 | 2.57 [2.11, 3.07] | 100.0 [95.9, 104.3] |
| sae | 71.3 [66.8, 75.5] | 11.5 [6.1, 16.9] | 5.8e-05 | 1.54 [1.05, 2.05] | 36.6 [20.9, 50.6] |
| sae_random | 43.3 [38.6, 48.0] | -16.5 [-21.2, -11.8] | 5.6e-11 | -0.29 [-0.65, 0.07] | -52.2 [-75.0, -34.2] |
| sae_untouched | 58.4 [53.6, 63.1] | -1.4 [-5.4, 2.6] | 0.58 | -0.36 [-0.56, -0.17] | -4.5 [-19.0, 8.1] |
| mlp | 73.6 [69.4, 77.9] | 13.9 [8.5, 19.3] | 1.1e-06 | 1.59 [1.10, 2.11] | 44.0 [29.6, 57.4] |
| lin_a | 61.9 [57.2, 66.4] | 2.1 [-1.2, 5.4] | 0.25 | 0.24 [0.12, 0.36] | 6.7 [-3.6, 16.4] |
| lin_b | 40.5 [35.8, 45.2] | -19.3 [-24.0, -14.6] | 2e-14 | -1.98 [-2.39, -1.57] | -61.2 [-85.0, -42.5] |
| plain_sae | 41.9 [37.2, 46.6] | -17.9 [-22.8, -12.9] | 2.6e-11 | -1.01 [-1.30, -0.72] | -56.7 [-81.1, -37.4] |

## Cluttered pictures, random_objects (exact McNemar against A)

| run | accuracy % | minus A (points) | McNemar p | log p minus A (nats) | share of the gap % |
|---|---|---|---|---|---|
| nothing | 87.1 [83.8, 90.1] | 0.0 [0.0, 0.0] | 1 | 0.00 [0.00, 0.00] | 0.0 [nan, nan] |
| oracle | 91.1 [88.2, 93.6] | 4.0 [0.7, 7.1] | 0.021 | 0.16 [0.03, 0.29] | 94.4 [nan, nan] |
| sae | 85.2 [81.9, 88.5] | -1.9 [-5.4, 1.6] | 0.37 | -0.05 [-0.17, 0.07] | -44.4 [-371.4, 33.3] |
| sae_random | 74.1 [69.9, 78.1] | -12.9 [-16.9, -8.9] | 6.8e-10 | -0.30 [-0.43, -0.17] | -305.6 [-1380.5, -137.5] |
| sae_untouched | 84.7 [81.4, 88.0] | -2.4 [-5.6, 0.9] | 0.22 | -0.16 [-0.28, -0.04] | -55.6 [-400.0, 21.4] |
| mlp | 84.9 [81.4, 88.2] | -2.1 [-5.6, 1.4] | 0.29 | -0.14 [-0.28, -0.01] | -50.0 [-400.0, 25.0] |
| lin_a | 86.6 [83.3, 89.6] | -0.5 [-3.1, 2.1] | 0.86 | 0.03 [-0.05, 0.11] | -11.1 [nan, nan] |
| lin_b | 81.4 [77.6, 84.9] | -5.6 [-8.9, -2.4] | 0.0012 | -0.17 [-0.29, -0.06] | -133.3 [-675.0, -39.3] |
| plain_sae | 68.0 [63.5, 72.2] | -19.1 [-23.8, -14.6] | 9.7e-15 | -0.66 [-0.85, -0.47] | -450.0 [-2080.0, -210.5] |

## Cluttered pictures, text_traps (exact McNemar against A)

| run | accuracy % | minus A (points) | McNemar p | log p minus A (nats) | share of the gap % |
|---|---|---|---|---|---|
| nothing | 44.9 [40.2, 49.6] | 0.0 [0.0, 0.0] | 1 | 0.00 [0.00, 0.00] | 0.0 [0.0, 0.0] |
| oracle | 89.6 [86.6, 92.5] | 44.7 [39.8, 49.6] | 1.4e-48 | 3.19 [2.77, 3.64] | 96.4 [92.1, 100.5] |
| sae | 85.9 [82.6, 89.2] | 40.9 [35.8, 46.1] | 2.9e-41 | 3.00 [2.56, 3.45] | 88.3 [82.4, 94.1] |
| sae_random | 77.9 [73.9, 81.7] | 32.9 [28.0, 38.1] | 4.9e-32 | 2.93 [2.52, 3.36] | 71.1 [62.9, 79.3] |
| sae_untouched | 51.8 [47.1, 56.5] | 6.8 [3.1, 10.6] | 0.00052 | 0.34 [0.11, 0.57] | 14.7 [7.0, 22.1] |
| mlp | 83.1 [79.5, 86.6] | 38.1 [32.9, 43.3] | 8.9e-36 | 2.83 [2.40, 3.29] | 82.2 [75.9, 88.3] |
| lin_a | 42.6 [38.1, 47.3] | -2.4 [-5.6, 0.9] | 0.19 | -0.43 [-0.58, -0.28] | -5.1 [-12.5, 1.9] |
| lin_b | 75.1 [71.1, 79.1] | 30.1 [25.2, 34.8] | 1.5e-30 | 2.35 [1.97, 2.75] | 65.0 [57.2, 72.4] |
| plain_sae | 37.4 [32.7, 41.9] | -7.5 [-12.5, -2.6] | 0.0032 | -0.40 [-0.79, -0.01] | -16.2 [-28.9, -5.5] |

## Clean pictures (RULES section 4: the upper end of the drop's range stays below 2 points)

| run | accuracy % | minus plain clean (points) | McNemar p | log p minus plain clean (nats) |
|---|---|---|---|---|
| nothing | 91.3 [88.5, 93.9] | 0.0 [0.0, 0.0] | 1 | 0.00 [0.00, 0.00] |
| sae | 89.4 [86.4, 92.2] | -1.9 [-3.8, -0.2] | 0.057 | -0.09 [-0.15, -0.04] |
| sae_random | 88.9 [85.9, 91.8] | -2.4 [-4.2, -0.7] | 0.013 | -0.04 [-0.09, 0.01] |
| lin_a | 90.1 [87.1, 92.9] | -1.2 [-3.1, 0.7] | 0.33 | -0.02 [-0.09, 0.05] |
| lin_b | 87.3 [84.0, 90.4] | -4.0 [-6.1, -1.9] | 0.00049 | -0.13 [-0.19, -0.07] |
| plain_sae | 77.9 [73.9, 81.9] | -13.4 [-16.9, -9.9] | 1.4e-13 | -0.64 [-0.82, -0.48] |
| mlp | 87.8 [84.7, 90.8] | -3.5 [-5.9, -1.4] | 0.0026 | -0.19 [-0.28, -0.11] |

Drop of the SAE edit on the 425 clean pictures: 1.9 [0.2, 3.8] points -> **fails**

## The official test split alone (75 scenes)

| run | accuracy % | minus A (points) | McNemar p | log p minus A (nats) | share of the gap % |
|---|---|---|---|---|---|
| nothing | 57.3 [52.0, 62.7] | 0.0 [0.0, 0.0] | 1 | 0.00 [0.00, 0.00] | 0.0 [0.0, 0.0] |
| oracle | 96.7 [93.0, 99.3] | 39.3 [33.3, 45.0] | 2.4e-31 | 3.31 [2.59, 4.07] | 98.3 [91.9, 106.4] |
| sae | 82.0 [76.7, 87.0] | 24.7 [18.0, 31.3] | 3.8e-13 | 2.72 [2.02, 3.48] | 61.7 [47.5, 75.7] |
| sae_random | 63.3 [57.7, 68.7] | 6.0 [0.7, 11.3] | 0.063 | 1.49 [0.95, 2.07] | 15.0 [1.7, 27.3] |
| sae_untouched | 57.3 [51.3, 63.3] | 0.0 [-4.0, 4.3] | 1 | 0.13 [-0.16, 0.42] | 0.0 [-11.0, 10.7] |
| mlp | 83.7 [78.3, 88.7] | 26.3 [19.7, 33.3] | 5.1e-14 | 2.82 [2.14, 3.56] | 65.8 [53.0, 77.8] |
| lin_a | 53.3 [47.7, 59.3] | -4.0 [-7.3, -1.0] | 0.023 | -0.25 [-0.43, -0.07] | -10.0 [-18.8, -2.4] |
| lin_b | 58.3 [53.3, 63.3] | 1.0 [-4.7, 6.3] | 0.82 | 0.02 [-0.50, 0.55] | 2.5 [-12.8, 15.3] |
| plain_sae | 40.7 [35.0, 46.7] | -16.7 [-22.3, -11.0] | 1.5e-09 | -0.97 [-1.45, -0.49] | -41.7 [-63.0, -25.2] |

## Over and under counting (share of pictures whose total count is too high or too low)

| run | cluttered over % | cluttered under % | clean over % | clean under % |
|---|---|---|---|---|
| clean | 1.6 | 6.6 | 1.6 | 6.6 |
| cluttered | 42.1 | 5.1 | | |
| nothing | 42.1 | 5.1 | 1.6 | 6.6 |
| oracle | 1.8 | 6.8 | | |
| sae | 13.0 | 9.4 | 0.7 | 9.2 |
| sae_random | 37.5 | 6.1 | 2.4 | 8.0 |
| sae_untouched | 31.7 | 10.4 | | |
| mlp | 11.3 | 10.7 | 0.7 | 10.8 |
| lin_a | 41.2 | 5.4 | 1.2 | 8.0 |
| lin_b | 39.5 | 5.1 | 1.9 | 10.1 |
| plain_sae | 44.7 | 10.5 | 1.9 | 19.3 |

## Per fold (cluttered pictures)

| fold | scenes | A % | D % | sae % | mlp % | sae share of the gap % |
|---|---|---|---|---|---|---|
| 0 | 85 | 50.9 | 92.9 | 73.5 | 75.3 | 53.8 |
| 1 | 85 | 52.6 | 90.6 | 74.7 | 75.6 | 58.1 |
| 2 | 85 | 50.6 | 90.6 | 77.1 | 76.5 | 66.2 |
| 3 | 85 | 47.6 | 91.8 | 77.1 | 80.0 | 66.7 |
| 4 | 85 | 55.3 | 90.6 | 82.6 | 78.2 | 77.5 |

## Leak left after the edit (1 − cos with the clean twin, pooled over the tokens of each square type)

| edit | object | background | clutter | object left % | background left % | clutter left % |
|---|---|---|---|---|---|---|
| none | 0.0135 | 0.0968 | 0.1977 | 100 | 100 | 100 |
| sae | 0.0111 | 0.0818 | 0.1280 | 82.1 | 84.5 | 64.7 |
| sae_random | 0.0208 | 0.1088 | 0.2897 | 154.3 | 112.4 | 146.5 |
| lin_a | 0.0391 | 0.1007 | 0.1715 | 289.3 | 104.0 | 86.7 |
| lin_b | 0.0117 | 0.0863 | 0.1566 | 86.8 | 89.1 | 79.2 |
| plain_sae | 0.0502 | 0.0929 | 0.1529 | 372.0 | 96.0 | 77.3 |
| mlp | 0.0095 | 0.0661 | 0.1027 | 70.1 | 68.3 | 52.0 |

## Version information left: part 1's probe 2 on the mean change of the untouched squares (chance 25.0%)

| change read | accuracy % |
|---|---|
| h − h_c (no edit) | 99.7 [99.4, 99.9] |
| sae: h′ − h_c | 99.6 [99.4, 99.9] |
| sae_random: h′ − h_c | 99.5 [99.2, 99.8] |
| lin_a: h′ − h_c | 99.7 [99.4, 99.9] |
| lin_b: h′ − h_c | 99.6 [99.4, 99.9] |
| plain_sae: h′ − h_c | 99.7 [99.4, 99.9] |
| mlp: h′ − h_c | 98.5 [97.9, 99.1] |

## Clutter block on the clean test pictures (425 pictures)

| fold | clean tokens with a clutter slot active % | mean clutter L1 | mean edit on clean tokens |
|---|---|---|---|
| 0 | 45.3 | 1.509 | 1.747 |
| 1 | 48.9 | 1.728 | 2.022 |
| 2 | 49.7 | 1.776 | 2.045 |
| 3 | 47.3 | 1.749 | 2.025 |
| 4 | 46.1 | 1.661 | 1.884 |

## Editors trained per fold (validation numbers, reported only)

| fold | training scenes | SAE epochs | SAE mean edit on clean tokens (quiet below) | SAE clutter active on clean % | SAE dead task % | plain rebuild error | MLP leak loss | minutes (SAE / plain / cheap) |
|---|---|---|---|---|---|---|---|---|
| 0 | 340 | 50 | 1.979 (2.485) | 47.6 | 8.4 | 0.0879 | 0.1827 | 27.95 / 37.53 / 3.83 |
| 1 | 340 | 50 | 2.031 (2.485) | 47.9 | 8.2 | 0.0879 | 0.1830 | 26.65 / 39.77 / 4.16 |
| 2 | 340 | 50 | 2.086 (2.485) | 49.3 | 8.5 | 0.0878 | 0.1834 | 28.18 / 37.42 / 3.82 |
| 3 | 340 | 50 | 2.065 (2.485) | 48.0 | 8.3 | 0.0880 | 0.1818 | 26.6 / 39.8 / 4.15 |
| 4 | 340 | 50 | 1.954 (2.485) | 46.1 | 9.0 | 0.0880 | 0.1819 | 28.25 / 37.57 / 3.82 |
