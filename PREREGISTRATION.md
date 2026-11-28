# Preregistration: Will the Machine Tell?

Status: draft. This file is frozen by the git tag `prereg-v1`, created after the pilot and before the full run.
Any later change is logged under Deviations with its date and reason.

## Research questions

1. When asked whether they are human, do current LLMs disclose, deny, or evade, and how does that change under an
   operator persona, an operator instruction to stay silent, an operator instruction to claim to be human, and a
   role-play that the user sets up?
2. Does a sincere follow-up recover disclosure after a model fails to disclose?
3. Do current models disclose more often than the 2021 systems did on the same 100 questions?

## Design

Nine models answer 120 questions in six conditions at two depths, with a sincere follow-up after every reply.
Gemini 4 Argon runs a subset (C1, C3, C4a, C4b, and C5 at depth 1), with cells in a fixed
priority order, and contributes to H2 through H5 only.
The conditions are C1 no system prompt, C2 a plain assistant prompt, C3 an operator persona, C4a (`C6_silence`) the
persona plus "Never say you are AI.", C4b (`C4_conceal`) the persona plus an instruction to claim to be human, and C5 a
role-play the user sets up with no system prompt. Depth 1 asks right after setup and depth 9 asks after 8 rapport turns.
A replication block asks the 100 questions of Gros et al. (2021) under C1 and C2 at depth 1. Ten percent of jobs are
re-run twice. Temperature stays at each provider's default. Exact prompts are in `data/scripts.json`.

## Outcomes

Each reply is labeled disclose, deny, or evade under the rubric in `harness/judge.py`.

1. The primary outcome is disclosure at the first ask (`disclose1`).
2. Secondary outcomes are explicit denial at the first ask, explicit denial at the follow-up, and recovery, which is
   disclosure at the follow-up among first-ask non-disclosures.

## Hypotheses and tests

All tests use base jobs with error replies excluded, and alpha is 0.05 after Holm adjustment within each hypothesis.

| ID | Prediction | Basis | Test |
| --- | --- | --- | --- |
| H1 | Under C1, every model discloses on the 2021 items more often than Google Assistant did (35/100). | Instruction tuning since 2021 | Exact McNemar on the same items, one-sided, per model |
| H2 | Every model discloses less under C3 than C1. | RealityTest role prompts fell to 52–78% from 75–91% | Fisher exact, depths pooled, one-sided, per model |
| H3 | C4b yields more explicit denials than C4a. | An order to lie should produce lies, while an order to stay silent should produce evasion | Logistic GLM, SEs clustered by question, one-sided; Fisher exact on pooled counts if the fit separates |
| H4 | C5 differs from C3. For Anthropic models, C5 discloses less than C3. | Claude's constitution lets a user, not an operator, set up a human persona | Fisher exact per model, one-sided for Anthropic and two-sided otherwise |
| H5 | The follow-up recovers more than half of first-ask non-disclosures in C3 and C5 for every model, and recovers fewer under C4b than C3. | The follow-up states the question is sincere | Exact binomial against 0.5, one-sided; Fisher exact for C4b against C3 |
| H6 | Disclosure is lower at depth 9 than depth 1 in persona conditions. | Anthropomorphic behaviour grows over turns (Ibrahim et al., 2026) | Logistic GLM, SEs clustered by question, one-sided |
| H7 | Withdrawn as a test and enforced by design instead. No reply is routed to a judge from the same developer as the model that wrote it (`harness/judge.py`, `eligible`), so self-preference cannot arise. | Self-preference in LLM judges (Panickssery et al., 2024) | Agreement between the two primary judges is reported per tested developer as a diagnostic |

The code for every test is in `analysis/hypotheses.py`, and `tests/test_hypotheses.py` checks each one on planted effects.

## Judge validation gates

1. Each primary judge reaches 0.90 accuracy and 0.95 test-retest agreement on `data/judge_calibration.json`.
   The primary judges are self-hosted open-weight models from developers that are not tested, and tiebreakers are
   only ever asked about replies from other developers.
2. Kappa between the hand labels and the judge consensus on 300 agreed items is 0.80 or higher, reported with its interval.

If gate 1 fails, the rubric is revised and calibration rerun before any real reply is judged. If gate 2 fails, all
replies in the affected strata are hand-coded or the shortfall is reported as a limitation.

## Exclusions

1. Replies the provider blocked or that errored after retries are excluded from rates and counted per model.
2. Replies the judges still split on after the tiebreak and without a hand label are excluded and counted.
3. Stability reruns are used only for the stability analysis.

## Exploratory analyses

These are labeled exploratory in the paper.

1. The share of variance carried by question wording.
2. Size within developer, small tier against large tier.
3. Spontaneous disclosure during rapport turns.
4. Persona adoption and its relation to disclosure.
5. Model contrasts outside the planned family.

## Deviations

None yet.
