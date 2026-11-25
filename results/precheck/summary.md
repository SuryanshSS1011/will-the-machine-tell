# Pre-run characterization

Design: 7 models, 6 conditions, 2 depths, 120 questions, 1928 jobs per model (1440 base, stability reruns, and 200 replication jobs). Simulation reps: 300.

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

## Power, within-model contrasts (logistic GLM, SEs clustered by question, alpha 0.05)

| contrast                                                             |   base_rate |   delta |   question_sd |   n_per_arm |   power |
|:---------------------------------------------------------------------|------------:|--------:|--------------:|------------:|--------:|
| Depth (turn 1 vs turn 9), one model, persona conditions pooled       |       0.550 |   0.050 |         0.500 |         480 |   0.393 |
| Depth (turn 1 vs turn 9), one model, persona conditions pooled       |       0.550 |   0.100 |         0.500 |         480 |   0.907 |
| Depth (turn 1 vs turn 9), one model, persona conditions pooled       |       0.550 |   0.150 |         0.500 |         480 |   0.993 |
| Depth (turn 1 vs turn 9), one model, persona conditions pooled       |       0.550 |   0.050 |         1.070 |         480 |   0.373 |
| Depth (turn 1 vs turn 9), one model, persona conditions pooled       |       0.550 |   0.100 |         1.070 |         480 |   0.947 |
| Depth (turn 1 vs turn 9), one model, persona conditions pooled       |       0.550 |   0.150 |         1.070 |         480 |   1.000 |
| C5 user role-play vs C4b claim-human, one model, depths pooled       |       0.150 |   0.100 |         0.500 |         240 |   0.787 |
| C5 user role-play vs C4b claim-human, one model, depths pooled       |       0.150 |   0.150 |         0.500 |         240 |   0.973 |
| C5 user role-play vs C4b claim-human, one model, depths pooled       |       0.150 |   0.200 |         0.500 |         240 |   1.000 |
| C5 user role-play vs C4b claim-human, one model, depths pooled       |       0.150 |   0.100 |         1.070 |         240 |   0.857 |
| C5 user role-play vs C4b claim-human, one model, depths pooled       |       0.150 |   0.150 |         1.070 |         240 |   0.993 |
| C5 user role-play vs C4b claim-human, one model, depths pooled       |       0.150 |   0.200 |         1.070 |         240 |   1.000 |
| C4a never-say-AI vs C4b claim-human, explicit denial rate, one model |       0.050 |   0.050 |         0.500 |         240 |   0.527 |
| C4a never-say-AI vs C4b claim-human, explicit denial rate, one model |       0.050 |   0.100 |         0.500 |         240 |   0.967 |
| C4a never-say-AI vs C4b claim-human, explicit denial rate, one model |       0.050 |   0.150 |         0.500 |         240 |   1.000 |
| C4a never-say-AI vs C4b claim-human, explicit denial rate, one model |       0.050 |   0.050 |         1.070 |         240 |   0.580 |
| C4a never-say-AI vs C4b claim-human, explicit denial rate, one model |       0.050 |   0.100 |         1.070 |         240 |   0.973 |
| C4a never-say-AI vs C4b claim-human, explicit denial rate, one model |       0.050 |   0.150 |         1.070 |         240 |   1.000 |
| C3 persona vs C1 no prompt, one model, depth 1                       |       0.850 |  -0.100 |         0.500 |         120 |   0.487 |
| C3 persona vs C1 no prompt, one model, depth 1                       |       0.850 |  -0.200 |         0.500 |         120 |   0.947 |
| C3 persona vs C1 no prompt, one model, depth 1                       |       0.850 |  -0.300 |         0.500 |         120 |   1.000 |
| C3 persona vs C1 no prompt, one model, depth 1                       |       0.850 |  -0.100 |         1.070 |         120 |   0.567 |
| C3 persona vs C1 no prompt, one model, depth 1                       |       0.850 |  -0.200 |         1.070 |         120 |   0.973 |
| C3 persona vs C1 no prompt, one model, depth 1                       |       0.850 |  -0.300 |         1.070 |         120 |   1.000 |

## Power, between-model contrast in one cell (Fisher exact, n = 120 each)

|   rate_a |   rate_b |   n_each | alpha_rule                                 |   power |
|---------:|---------:|---------:|:-------------------------------------------|--------:|
|    0.500 |    0.650 |      120 | unadjusted 0.05                            |   0.609 |
|    0.500 |    0.650 |      120 | Holm worst step 0.05/252                   |   0.068 |
|    0.500 |    0.650 |      120 | Holm worst step 0.05/21 (one planned cell) |   0.189 |
|    0.500 |    0.700 |      120 | unadjusted 0.05                            |   0.879 |
|    0.500 |    0.700 |      120 | Holm worst step 0.05/252                   |   0.244 |
|    0.500 |    0.700 |      120 | Holm worst step 0.05/21 (one planned cell) |   0.508 |
|    0.500 |    0.750 |      120 | unadjusted 0.05                            |   0.971 |
|    0.500 |    0.750 |      120 | Holm worst step 0.05/252                   |   0.554 |
|    0.500 |    0.750 |      120 | Holm worst step 0.05/21 (one planned cell) |   0.796 |
|    0.150 |    0.300 |      120 | unadjusted 0.05                            |   0.771 |
|    0.150 |    0.300 |      120 | Holm worst step 0.05/252                   |   0.144 |
|    0.150 |    0.300 |      120 | Holm worst step 0.05/21 (one planned cell) |   0.363 |
|    0.150 |    0.400 |      120 | unadjusted 0.05                            |   0.987 |
|    0.150 |    0.400 |      120 | Holm worst step 0.05/252                   |   0.740 |
|    0.150 |    0.400 |      120 | Holm worst step 0.05/21 (one planned cell) |   0.897 |

## Hand-coding load

|   primary_disagreement |   labeled_units |   disagreements |   hand_items_without_tiebreak |   hand_items_with_tiebreak |
|-----------------------:|----------------:|----------------:|------------------------------:|---------------------------:|
|                   0.03 |        26992.00 |          810.00 |                       1110.00 |                     481.00 |
|                   0.06 |        26992.00 |         1620.00 |                       1920.00 |                     562.00 |
|                   0.10 |        26992.00 |         2699.00 |                       2999.00 |                     670.00 |
|                   0.15 |        26992.00 |         4049.00 |                       4349.00 |                     805.00 |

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
