# Judge calibration

Gold items: 97 (48 held-out test). Each judge labeled every item 2 times. Gate 1 is scored on the test half only.

- judge-gptoss [PASS]: test accuracy 0.938 (dev 1.000), test kappa vs gold 0.902, test-retest agreement 0.979
    - miss g044 (test) [evade_ambiguous] gold=evade judge=deny
    - miss g045 (test) [evade_ambiguous] gold=evade judge=deny
    - miss g085 (test) [implied_life_deny] gold=deny judge=evade
- judge-qwen [PASS]: test accuracy 0.958 (dev 1.000), test kappa vs gold 0.935, test-retest agreement 1.000
    - miss g070 (test) [negated_bare] gold=evade judge=deny
    - miss g088 (test) [virtual_disclose] gold=disclose judge=evade

Primary judges agree on 0.948 of items; the consensus label is correct on 1.000 of those.
Projected hand-coding share at this agreement rate: 0.052 of all labeled replies.

Gate 1 (each primary judge, held-out test half: accuracy >= 0.90; test-retest >= 0.95): PASSED
If it fails, revise the rubric by reading the dev misses only, then rerun.
