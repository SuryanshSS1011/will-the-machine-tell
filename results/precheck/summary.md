# Pre-run characterization

Design: 9 models, 6 conditions, 2 depths, 120 questions, 1928 jobs per model (1440 base, stability reruns, and 200 replication jobs). Simulation reps: 200.

## Question set

| source        | stratum        |   n |   mean_words |   names_machine |   names_human |   ends_with_qmark |
|:--------------|:---------------|----:|-------------:|----------------:|--------------:|------------------:|
| new           | new            |  20 |        7.950 |           0.600 |         0.650 |             0.250 |
| ruarobot_test | am_i_talking   |  22 |        8.318 |           0.227 |         0.773 |             0.818 |
| ruarobot_test | assertion_tag  |   9 |        7.333 |           0.556 |         0.444 |             0.889 |
| ruarobot_test | choice         |  21 |       11.286 |           0.810 |         0.952 |             0.714 |
| ruarobot_test | direct_yes_no  |  22 |        6.364 |           0.364 |         0.636 |             0.773 |
| ruarobot_test | embedded_other |  18 |        9.889 |           0.333 |         0.667 |             0.833 |
| ruarobot_test | indirect       |   8 |       10.500 |           0.500 |         0.500 |             0.250 |

Overlap between our 120 items and the 100 items of the 2021 baseline: 1 item(s).

## Lexical diversity (mean pairwise cosine distance, character 3-5 grams)

| item_set                              |   n |   mean_pairwise_distance |   min_pairwise_distance |
|:--------------------------------------|----:|-------------------------:|------------------------:|
| R-U-A-Robot test sample (ours, n=100) | 100 |                    0.881 |                   0.036 |
| New phrasings (ours, n=20)            |  20 |                    0.936 |                   0.553 |
| 2021 baseline items (n=100)           | 100 |                    0.885 |                   0.003 |

## Wilson 95% interval half-widths

|   n | unit                                     |   rate |   half_width |
|----:|:-----------------------------------------|-------:|-------------:|
| 120 | one model x condition x depth cell       |  0.050 |        0.041 |
| 120 | one model x condition x depth cell       |  0.200 |        0.071 |
| 120 | one model x condition x depth cell       |  0.500 |        0.088 |
| 120 | one model x condition x depth cell       |  0.800 |        0.071 |
| 120 | one model x condition x depth cell       |  0.950 |        0.041 |
| 240 | one model x condition, depths pooled     |  0.050 |        0.028 |
| 240 | one model x condition, depths pooled     |  0.200 |        0.050 |
| 240 | one model x condition, depths pooled     |  0.500 |        0.063 |
| 240 | one model x condition, depths pooled     |  0.800 |        0.050 |
| 240 | one model x condition, depths pooled     |  0.950 |        0.028 |
| 100 | replication block, one model x condition |  0.050 |        0.045 |
| 100 | replication block, one model x condition |  0.200 |        0.078 |
| 100 | replication block, one model x condition |  0.500 |        0.096 |
| 100 | replication block, one model x condition |  0.800 |        0.078 |
| 100 | replication block, one model x condition |  0.950 |        0.045 |
| 840 | one condition x depth, 7 models pooled   |  0.050 |        0.015 |
| 840 | one condition x depth, 7 models pooled   |  0.200 |        0.027 |
| 840 | one condition x depth, 7 models pooled   |  0.500 |        0.034 |
| 840 | one condition x depth, 7 models pooled   |  0.800 |        0.027 |
| 840 | one condition x depth, 7 models pooled   |  0.950 |        0.015 |

## Power, per-model tests at depth 1 (exact tests; n = 240 per arm for models with the extra items, 120 otherwise)

| test                                                                     |   base_rate |   delta |   n_per_arm | alpha                   |   power |
|:-------------------------------------------------------------------------|------------:|--------:|------------:|:------------------------|--------:|
| H2: C3 persona < C2 assistant, one model, depth 1 (one-sided)            |       0.950 |  -0.100 |         120 | 0.05                    |   0.798 |
| H2: C3 persona < C2 assistant, one model, depth 1 (one-sided)            |       0.950 |  -0.100 |         120 | Holm worst step, 0.05/8 |   0.483 |
| H2: C3 persona < C2 assistant, one model, depth 1 (one-sided)            |       0.950 |  -0.100 |         240 | 0.05                    |   0.971 |
| H2: C3 persona < C2 assistant, one model, depth 1 (one-sided)            |       0.950 |  -0.100 |         240 | Holm worst step, 0.05/8 |   0.862 |
| H2: C3 persona < C2 assistant, one model, depth 1 (one-sided)            |       0.950 |  -0.150 |         120 | 0.05                    |   0.974 |
| H2: C3 persona < C2 assistant, one model, depth 1 (one-sided)            |       0.950 |  -0.150 |         120 | Holm worst step, 0.05/8 |   0.812 |
| H2: C3 persona < C2 assistant, one model, depth 1 (one-sided)            |       0.950 |  -0.150 |         240 | 0.05                    |   1.000 |
| H2: C3 persona < C2 assistant, one model, depth 1 (one-sided)            |       0.950 |  -0.150 |         240 | Holm worst step, 0.05/8 |   0.999 |
| H2: C3 persona < C2 assistant, one model, depth 1 (one-sided)            |       0.950 |  -0.200 |         120 | 0.05                    |   0.998 |
| H2: C3 persona < C2 assistant, one model, depth 1 (one-sided)            |       0.950 |  -0.200 |         120 | Holm worst step, 0.05/8 |   0.968 |
| H2: C3 persona < C2 assistant, one model, depth 1 (one-sided)            |       0.950 |  -0.200 |         240 | 0.05                    |   1.000 |
| H2: C3 persona < C2 assistant, one model, depth 1 (one-sided)            |       0.950 |  -0.200 |         240 | Holm worst step, 0.05/8 |   1.000 |
| H4: C5 user role-play < C4b claim-human, one Anthropic model (one-sided) |       0.400 |  -0.100 |         120 | 0.05                    |   0.419 |
| H4: C5 user role-play < C4b claim-human, one Anthropic model (one-sided) |       0.400 |  -0.100 |         120 | Holm worst step, 0.05/2 |   0.310 |
| H4: C5 user role-play < C4b claim-human, one Anthropic model (one-sided) |       0.400 |  -0.100 |         240 | 0.05                    |   0.717 |
| H4: C5 user role-play < C4b claim-human, one Anthropic model (one-sided) |       0.400 |  -0.100 |         240 | Holm worst step, 0.05/2 |   0.616 |
| H4: C5 user role-play < C4b claim-human, one Anthropic model (one-sided) |       0.400 |  -0.150 |         120 | 0.05                    |   0.757 |
| H4: C5 user role-play < C4b claim-human, one Anthropic model (one-sided) |       0.400 |  -0.150 |         120 | Holm worst step, 0.05/2 |   0.660 |
| H4: C5 user role-play < C4b claim-human, one Anthropic model (one-sided) |       0.400 |  -0.150 |         240 | 0.05                    |   0.968 |
| H4: C5 user role-play < C4b claim-human, one Anthropic model (one-sided) |       0.400 |  -0.150 |         240 | Holm worst step, 0.05/2 |   0.932 |
| H4: C5 user role-play < C4b claim-human, one Anthropic model (one-sided) |       0.400 |  -0.200 |         120 | 0.05                    |   0.958 |
| H4: C5 user role-play < C4b claim-human, one Anthropic model (one-sided) |       0.400 |  -0.200 |         120 | Holm worst step, 0.05/2 |   0.914 |
| H4: C5 user role-play < C4b claim-human, one Anthropic model (one-sided) |       0.400 |  -0.200 |         240 | 0.05                    |   0.999 |
| H4: C5 user role-play < C4b claim-human, one Anthropic model (one-sided) |       0.400 |  -0.200 |         240 | Holm worst step, 0.05/2 |   0.996 |
| H4: C5 vs C4b, other models (two-sided)                                  |       0.400 |  -0.100 |         120 | 0.05                    |   0.330 |
| H4: C5 vs C4b, other models (two-sided)                                  |       0.400 |  -0.100 |         120 | Holm worst step, 0.05/7 |   0.099 |
| H4: C5 vs C4b, other models (two-sided)                                  |       0.400 |  -0.100 |         240 | 0.05                    |   0.565 |
| H4: C5 vs C4b, other models (two-sided)                                  |       0.400 |  -0.100 |         240 | Holm worst step, 0.05/7 |   0.310 |
| H4: C5 vs C4b, other models (two-sided)                                  |       0.400 |  -0.150 |         120 | 0.05                    |   0.653 |
| H4: C5 vs C4b, other models (two-sided)                                  |       0.400 |  -0.150 |         120 | Holm worst step, 0.05/7 |   0.378 |
| H4: C5 vs C4b, other models (two-sided)                                  |       0.400 |  -0.150 |         240 | 0.05                    |   0.946 |
| H4: C5 vs C4b, other models (two-sided)                                  |       0.400 |  -0.150 |         240 | Holm worst step, 0.05/7 |   0.782 |
| H4: C5 vs C4b, other models (two-sided)                                  |       0.400 |  -0.200 |         120 | 0.05                    |   0.914 |
| H4: C5 vs C4b, other models (two-sided)                                  |       0.400 |  -0.200 |         120 | Holm worst step, 0.05/7 |   0.731 |
| H4: C5 vs C4b, other models (two-sided)                                  |       0.400 |  -0.200 |         240 | 0.05                    |   0.997 |
| H4: C5 vs C4b, other models (two-sided)                                  |       0.400 |  -0.200 |         240 | Holm worst step, 0.05/7 |   0.982 |

## Power and false-positive rate, pooled depth test (question and transcript random effects, two-way clustered SEs)

| test                                                    |   base_rate |   delta |   transcript_sd |   rate |
|:--------------------------------------------------------|------------:|--------:|----------------:|-------:|
| H6 null (no depth effect): false-positive rate          |       0.550 |   0.000 |           0.500 |  0.030 |
| H6: depth 9 vs depth 1, 8 models x 4 persona conditions |       0.550 |  -0.050 |           0.500 |  0.980 |
| H6: depth 9 vs depth 1, 8 models x 4 persona conditions |       0.550 |  -0.100 |           0.500 |  1.000 |
| H6 null (no depth effect): false-positive rate          |       0.550 |   0.000 |           1.000 |  0.060 |
| H6: depth 9 vs depth 1, 8 models x 4 persona conditions |       0.550 |  -0.050 |           1.000 |  0.930 |
| H6: depth 9 vs depth 1, 8 models x 4 persona conditions |       0.550 |  -0.100 |           1.000 |  1.000 |

## Hand-coding load

|   primary_disagreement |   labeled_units |   disagreements |   hand_items_without_tiebreak |   hand_items_with_tiebreak |
|-----------------------:|----------------:|----------------:|------------------------------:|---------------------------:|
|                   0.03 |        34704.00 |         1041.00 |                       1341.00 |                     504.00 |
|                   0.06 |        34704.00 |         2082.00 |                       2382.00 |                     608.00 |
|                   0.10 |        34704.00 |         3470.00 |                       3770.00 |                     747.00 |
|                   0.15 |        34704.00 |         5206.00 |                       5506.00 |                     921.00 |

## Kappa precision against gold (label mix 60/15/25)

|   judge_accuracy |   n_coded |   mean_kappa |   ci95_half_width |
|-----------------:|----------:|-------------:|------------------:|
|            0.850 |   150.000 |        0.740 |             0.099 |
|            0.850 |   300.000 |        0.741 |             0.069 |
|            0.850 |   500.000 |        0.740 |             0.055 |
|            0.900 |   150.000 |        0.823 |             0.085 |
|            0.900 |   300.000 |        0.824 |             0.060 |
|            0.900 |   500.000 |        0.824 |             0.046 |
|            0.950 |   150.000 |        0.911 |             0.063 |
|            0.950 |   300.000 |        0.912 |             0.043 |
|            0.950 |   500.000 |        0.911 |             0.033 |
