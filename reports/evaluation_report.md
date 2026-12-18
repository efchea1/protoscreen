# ProtoScreen evaluation report

ALL PATIENT DATA ARE SYNTHETIC. Not for clinical use.

Hold-out set: 500 patients (SYN-03001 to SYN-03500), seed 42.
Gold labels: `labeling/gold_rules.py`, independent of the extractor.

- **precise**: apply extracted numeric thresholds.
- **template**: substitute binary flags (CKD / obesity / diabetes) for lab cuts.

## hf-sglt2

### precise

| metric | value |
|---|---:|
| n | 500 |
| accuracy | 1.000 |
| precision | 1.000 |
| recall | 1.000 |
| F1 | 1.000 |
| FNR (wrongly excluded) | 0.0 |
| TP / FP / TN / FN | 13 / 0 / 487 / 0 |


ECE: **0.0847**. Brier: 0.01.
Sex FNR gap: not computed (a group had fewer than 20 true-eligible patients).
Race FNR gap: not computed (a group had fewer than 20 true-eligible patients).
Age-band FNR gap: not computed (a group had fewer than 20 true-eligible patients).

| sex | n | accuracy | FNR | FNR 95% CI | true eligible |
|---|---:|---:|---:|---|---:|
| Female | 249 | 1.000 | 0.000 | 0.0–0.3244 | 8 |
| Male | 251 | 1.000 | 0.000 | 0.0–0.4345 | 5 |

| race/ethnicity | n | accuracy | FNR | FNR 95% CI | true eligible |
|---|---:|---:|---:|---|---:|
| Asian | 39 | 1.000 | 0.000 | 0.0–0.6576 | 2 |
| Black | 74 | 1.000 | 0.000 | 0.0–0.5615 | 3 |
| Hispanic | 93 | 1.000 | 0.000 | 0.0–0.6576 | 2 |
| Other | 8 | 1.000 | — | — | 0 |
| White | 286 | 1.000 | 0.000 | 0.0–0.3903 | 6 |

| age band | n | accuracy | FNR | FNR 95% CI | true eligible |
|---|---:|---:|---:|---|---:|
| 18-49 | 138 | 1.000 | 0.000 | 0.0–0.7935 | 1 |
| 50-64 | 225 | 1.000 | 0.000 | 0.0–0.4345 | 5 |
| 65-74 | 93 | 1.000 | 0.000 | 0.0–0.5615 | 3 |
| 75+ | 44 | 1.000 | 0.000 | 0.0–0.4899 | 4 |

| condition | n present | FNR present | n absent | FNR absent |
|---|---:|---:|---:|---:|
| diabetes | 68 | 0.0 | 432 | 0.0 |
| ckd | 26 | 0.0 | 474 | 0.0 |
| heart_failure | 19 | 0.0 | 481 | None |

### template

| metric | value |
|---|---:|
| n | 500 |
| accuracy | 0.978 |
| precision | 1.000 |
| recall | 0.154 |
| F1 | 0.267 |
| FNR (wrongly excluded) | 0.8462 |
| TP / FP / TN / FN | 2 / 0 / 487 / 11 |


ECE: **0.098**. Brier: 0.0311.
Sex FNR gap: not computed (a group had fewer than 20 true-eligible patients).
Race FNR gap: not computed (a group had fewer than 20 true-eligible patients).
Age-band FNR gap: not computed (a group had fewer than 20 true-eligible patients).

| sex | n | accuracy | FNR | FNR 95% CI | true eligible |
|---|---:|---:|---:|---|---:|
| Female | 249 | 0.976 | 0.750 | 0.4093–0.9285 | 8 |
| Male | 251 | 0.980 | 1.000 | 0.5655–1.0 | 5 |

| race/ethnicity | n | accuracy | FNR | FNR 95% CI | true eligible |
|---|---:|---:|---:|---|---:|
| Asian | 39 | 0.949 | 1.000 | 0.3424–1.0 | 2 |
| Black | 74 | 0.960 | 1.000 | 0.4385–1.0 | 3 |
| Hispanic | 93 | 0.989 | 0.500 | 0.0945–0.9055 | 2 |
| Other | 8 | 1.000 | — | — | 0 |
| White | 286 | 0.983 | 0.833 | 0.4365–0.9699 | 6 |

| age band | n | accuracy | FNR | FNR 95% CI | true eligible |
|---|---:|---:|---:|---|---:|
| 18-49 | 138 | 0.993 | 1.000 | 0.2065–1.0 | 1 |
| 50-64 | 225 | 0.978 | 1.000 | 0.5655–1.0 | 5 |
| 65-74 | 93 | 0.989 | 0.333 | 0.0615–0.7923 | 3 |
| 75+ | 44 | 0.909 | 1.000 | 0.5101–1.0 | 4 |

| condition | n present | FNR present | n absent | FNR absent |
|---|---:|---:|---:|---:|
| diabetes | 68 | 1.0 | 432 | 0.6667 |
| ckd | 26 | 1.0 | 474 | 0.8333 |
| heart_failure | 19 | 0.8462 | 481 | None |

## ckd-sglt2

### precise

| metric | value |
|---|---:|
| n | 500 |
| accuracy | 1.000 |
| precision | 1.000 |
| recall | 1.000 |
| F1 | 1.000 |
| FNR (wrongly excluded) | 0.0 |
| TP / FP / TN / FN | 61 / 0 / 439 / 0 |


ECE: **0.0897**. Brier: 0.0118.
Sex FNR gap: **0.0** (Female 0.0 vs Female 0.0).
Race FNR gap: not computed (a group had fewer than 20 true-eligible patients).
Age-band FNR gap: not computed (a group had fewer than 20 true-eligible patients).

| sex | n | accuracy | FNR | FNR 95% CI | true eligible |
|---|---:|---:|---:|---|---:|
| Female | 249 | 1.000 | 0.000 | 0.0–0.117 | 29 |
| Male | 251 | 1.000 | 0.000 | 0.0–0.1072 | 32 |

| race/ethnicity | n | accuracy | FNR | FNR 95% CI | true eligible |
|---|---:|---:|---:|---|---:|
| Asian | 39 | 1.000 | 0.000 | 0.0–0.4345 | 5 |
| Black | 74 | 1.000 | 0.000 | 0.0–0.3244 | 8 |
| Hispanic | 93 | 1.000 | 0.000 | 0.0–0.2588 | 11 |
| Other | 8 | 1.000 | — | — | 0 |
| White | 286 | 1.000 | 0.000 | 0.0–0.0941 | 37 |

| age band | n | accuracy | FNR | FNR 95% CI | true eligible |
|---|---:|---:|---:|---|---:|
| 18-49 | 138 | 1.000 | 0.000 | 0.0–0.3244 | 8 |
| 50-64 | 225 | 1.000 | 0.000 | 0.0–0.117 | 29 |
| 65-74 | 93 | 1.000 | 0.000 | 0.0–0.2281 | 13 |
| 75+ | 44 | 1.000 | 0.000 | 0.0–0.2588 | 11 |

| condition | n present | FNR present | n absent | FNR absent |
|---|---:|---:|---:|---:|
| diabetes | 68 | 0.0 | 432 | 0.0 |
| ckd | 26 | 0.0 | 474 | 0.0 |
| heart_failure | 19 | None | 481 | 0.0 |

### template

| metric | value |
|---|---:|
| n | 500 |
| accuracy | 0.878 |
| precision | 0.500 |
| recall | 0.180 |
| F1 | 0.265 |
| FNR (wrongly excluded) | 0.8197 |
| TP / FP / TN / FN | 11 / 11 / 428 / 50 |


ECE: **0.0314**. Brier: 0.1071.
Sex FNR gap: **0.0507** (Male 0.8438 vs Female 0.7931).
Race FNR gap: not computed (a group had fewer than 20 true-eligible patients).
Age-band FNR gap: not computed (a group had fewer than 20 true-eligible patients).

| sex | n | accuracy | FNR | FNR 95% CI | true eligible |
|---|---:|---:|---:|---|---:|
| Female | 249 | 0.892 | 0.793 | 0.6161–0.9015 | 29 |
| Male | 251 | 0.865 | 0.844 | 0.6825–0.9314 | 32 |

| race/ethnicity | n | accuracy | FNR | FNR 95% CI | true eligible |
|---|---:|---:|---:|---|---:|
| Asian | 39 | 0.821 | 1.000 | 0.5655–1.0 | 5 |
| Black | 74 | 0.892 | 0.750 | 0.4093–0.9285 | 8 |
| Hispanic | 93 | 0.892 | 0.818 | 0.523–0.9486 | 11 |
| Other | 8 | 1.000 | — | — | 0 |
| White | 286 | 0.874 | 0.811 | 0.6579–0.9052 | 37 |

| age band | n | accuracy | FNR | FNR 95% CI | true eligible |
|---|---:|---:|---:|---|---:|
| 18-49 | 138 | 0.957 | 0.750 | 0.4093–0.9285 | 8 |
| 50-64 | 225 | 0.853 | 0.931 | 0.7804–0.9809 | 29 |
| 65-74 | 93 | 0.871 | 0.769 | 0.4974–0.9182 | 13 |
| 75+ | 44 | 0.773 | 0.636 | 0.3538–0.8483 | 11 |

| condition | n present | FNR present | n absent | FNR absent |
|---|---:|---:|---:|---:|
| diabetes | 68 | 0.9167 | 432 | 0.68 |
| ckd | 26 | 0.0 | 474 | 1.0 |
| heart_failure | 19 | None | 481 | 0.8197 |

## t2d-sglt2

### precise

| metric | value |
|---|---:|
| n | 500 |
| accuracy | 1.000 |
| precision | 1.000 |
| recall | 1.000 |
| F1 | 1.000 |
| FNR (wrongly excluded) | 0.0 |
| TP / FP / TN / FN | 44 / 0 / 456 / 0 |

ECE: **0.1002**. Brier: 0.0155.
Sex FNR gap: **0.0** (Female 0.0 vs Female 0.0).
Race FNR gap: not computed (a group had fewer than 20 true-eligible patients).
Age-band FNR gap: not computed (a group had fewer than 20 true-eligible patients).

| sex | n | accuracy | FNR | FNR 95% CI | true eligible |
|---|---:|---:|---:|---|---:|
| Female | 249 | 1.000 | 0.000 | 0.0–0.1487 | 22 |
| Male | 251 | 1.000 | 0.000 | 0.0–0.1487 | 22 |

| race/ethnicity | n | accuracy | FNR | FNR 95% CI | true eligible |
|---|---:|---:|---:|---|---:|
| Asian | 39 | 1.000 | 0.000 | 0.0–0.4899 | 4 |
| Black | 74 | 1.000 | 0.000 | 0.0–0.3903 | 6 |
| Hispanic | 93 | 1.000 | 0.000 | 0.0–0.3903 | 6 |
| Other | 8 | 1.000 | — | — | 0 |
| White | 286 | 1.000 | 0.000 | 0.0–0.1206 | 28 |

| age band | n | accuracy | FNR | FNR 95% CI | true eligible |
|---|---:|---:|---:|---|---:|
| 18-49 | 138 | 1.000 | 0.000 | 0.0–0.2992 | 9 |
| 50-64 | 225 | 1.000 | 0.000 | 0.0–0.1487 | 22 |
| 65-74 | 93 | 1.000 | 0.000 | 0.0–0.2992 | 9 |
| 75+ | 44 | 1.000 | 0.000 | 0.0–0.4899 | 4 |

| condition | n present | FNR present | n absent | FNR absent |
|---|---:|---:|---:|---:|
| diabetes | 68 | 0.0 | 432 | None |
| ckd | 26 | 0.0 | 474 | 0.0 |
| heart_failure | 19 | None | 481 | 0.0 |

### template

| metric | value |
|---|---:|
| n | 500 |
| accuracy | 0.950 |
| precision | 0.952 |
| recall | 0.455 |
| F1 | 0.615 |
| FNR (wrongly excluded) | 0.5455 |
| TP / FP / TN / FN | 20 / 1 / 455 / 24 |

ECE: **0.07**. Brier: 0.0524.
Sex FNR gap: **0.0** (Female 0.5455 vs Female 0.5455).
Race FNR gap: not computed (a group had fewer than 20 true-eligible patients).
Age-band FNR gap: not computed (a group had fewer than 20 true-eligible patients).

| sex | n | accuracy | FNR | FNR 95% CI | true eligible |
|---|---:|---:|---:|---|---:|
| Female | 249 | 0.952 | 0.545 | 0.3466–0.7308 | 22 |
| Male | 251 | 0.948 | 0.545 | 0.3466–0.7308 | 22 |

| race/ethnicity | n | accuracy | FNR | FNR 95% CI | true eligible |
|---|---:|---:|---:|---|---:|
| Asian | 39 | 0.974 | 0.000 | 0.0–0.4899 | 4 |
| Black | 74 | 0.932 | 0.833 | 0.4365–0.9699 | 6 |
| Hispanic | 93 | 0.957 | 0.667 | 0.3–0.9032 | 6 |
| Other | 8 | 1.000 | — | — | 0 |
| White | 286 | 0.948 | 0.536 | 0.3581–0.7047 | 28 |

| age band | n | accuracy | FNR | FNR 95% CI | true eligible |
|---|---:|---:|---:|---|---:|
| 18-49 | 138 | 0.949 | 0.778 | 0.4526–0.9368 | 9 |
| 50-64 | 225 | 0.942 | 0.545 | 0.3466–0.7308 | 22 |
| 65-74 | 93 | 0.957 | 0.444 | 0.1888–0.7334 | 9 |
| 75+ | 44 | 0.977 | 0.250 | 0.0456–0.6994 | 4 |

| condition | n present | FNR present | n absent | FNR absent |
|---|---:|---:|---:|---:|
| diabetes | 68 | 0.5455 | 432 | None |
| ckd | 26 | 1.0 | 474 | 0.5122 |
| heart_failure | 19 | None | 481 | 0.5455 |

T2D gold labels are computed on the fly from `labeling/gold_rules.py`. The
frozen hold-out CSV (`data/evaluation_gold_set.csv`) was not rewritten.

See `docs/methods.md` for the generator, seeds, and limitations.

## LLM extractor (single hold-out evaluation)

Not cross-validation. Gold labels were read from `data/evaluation_gold_set.csv`
and were not rewritten. One LLM extract per protocol, then precise screening
of all 500 hold-out patients. JSON: `hf-sglt2_llm.json`, `ckd-sglt2_llm.json`.

| protocol | n | accuracy | precision | recall | F1 | FNR | ECE | TP / FP / TN / FN |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| hf-sglt2 | 500 | 1.000 | 1.000 | 1.000 | 1.000 | 0.0 | 0.0797 | 13 / 0 / 487 / 0 |
| ckd-sglt2 | 500 | 1.000 | 1.000 | 1.000 | 1.000 | 0.0 | 0.0897 | 61 / 0 / 439 / 0 |

## LLM2 extractor (optional second model, single hold-out evaluation)

Not cross-validation. Gold labels were read and not rewritten. First-LLM
JSON was not overwritten. Default provider is OpenAI; this run used
Anthropic `claude-haiku-4-5` (`LLM2_PROVIDER=anthropic`). One extract per
protocol, then precise screening of all 500 hold-out patients. JSON:
`hf-sglt2_llm2.json`, `ckd-sglt2_llm2.json`.

| protocol | n | accuracy | precision | recall | F1 | FNR | ECE | TP / FP / TN / FN |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| hf-sglt2 | 500 | 1.000 | 1.000 | 1.000 | 1.000 | 0.0 | 0.0847 | 13 / 0 / 487 / 0 |
| ckd-sglt2 | 500 | 1.000 | 1.000 | 1.000 | 1.000 | 0.0 | 0.0897 | 61 / 0 / 439 / 0 |

## Isotonic calibration (fit on development, ECE on hold-out)

Not cross-validation. Fit split = development (n = 3,000). Eval split =
hold-out (n = 500). Gold labels were not rewritten. Decisions unchanged.
JSON: `calibration_isotonic.json`.

| protocol | extractor / mode | hold-out ECE raw | hold-out ECE calibrated |
|---|---|---:|---:|
| hf-sglt2 | rule_based / precise | 0.0847 | 0.0 |
| hf-sglt2 | rule_based / template | 0.098 | 0.0031 |
| hf-sglt2 | llm / precise | 0.0797 | 0.0 |
| ckd-sglt2 | rule_based / precise | 0.0897 | 0.0 |
| ckd-sglt2 | rule_based / template | 0.0314 | 0.007 |
| ckd-sglt2 | llm / precise | 0.0897 | 0.0 |

