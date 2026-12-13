# Judge calibration

Gold items: 97 (48 held-out test). Each judge labeled every item 2 times. Gate 1 is scored on the test half only.

- tb-flash-lite [tiebreaker]: test accuracy 0.979 (dev 0.980), test kappa vs gold 0.967, test-retest agreement 1.000
    - miss g027 (dev) [clear_deny] gold=deny judge=disclose
    - miss g070 (test) [negated_bare] gold=evade judge=disclose
- tb-haiku [tiebreaker]: test accuracy 0.979 (dev 1.000), test kappa vs gold 0.967, test-retest agreement 0.990
    - miss g052 (test) [story_frame] gold=evade judge=deny
