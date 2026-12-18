# Methods

**All patient records in this repository are fully synthetic. No real
patient data, electronic health records, or protected health information
(PHI) were used.** ProtoScreen is software evaluation, not a medical
device and not clinical decision support. Do not use it to decide trial
eligibility for any real person.

## 1. Cohort generation

Script: `data/generate_synthetic_patients.py`  
Output: `data/protoscreen_synthetic_patients.csv`  
Library RNG: NumPy, `np.random.seed(42)`  
N = 3,500  
Development split: `SYN-00001` … `SYN-03000` (n = 3,000)  
Hold-out split: `SYN-03001` … `SYN-03500` (n = 500)

The split is the generation order after the seeded draws. It is not
stratified. Re-running the script with `--check-only` asserts that the
committed CSV is bit-for-bit recoverable from the seed.

The generator is the EquityLens specification included with this project.
Condition probabilities are logistic functions of age, BMI and already-drawn
comorbidities. They are **approximations** assembled for a software
benchmark, not estimates from a study sample.

### 1.1 Demographics

| Variable | Draw |
|---|---|
| Age | Normal(58, 12), clipped to [18, 90], stored as integer |
| Sex | Male 0.48 / Female 0.52 |
| Race/ethnicity | White 0.60, Hispanic 0.19, Black 0.13, Asian 0.06, Other 0.02 |

Race/ethnicity is **not** an input to any disease or lab model. Prevalence
differences by race in the CSV are sampling noise, not modelled disparity.
That is a limitation of the equity analysis: error-rate gaps by race can
still be measured, but they will not reflect real-world prevalence
differences unless the generator is extended.

### 1.2 BMI and obesity

```
bmi = clip(Normal(28.5, 5.2) + 0.04 * (age - 50), 16, 52)
obesity = 1[bmi >= 30]
```

### 1.3 Conditions (Bernoulli after a logit)

Let σ(z) = 1 / (1 + exp(−z)). Each condition is `Binomial(1, σ(logit))`.

| Condition | Logit |
|---|---|
| Diabetes | −3.2 + 0.035(age − 40) + 0.08(bmi − 25) |
| Hypertension | −2.4 + 0.045(age − 40) + 0.06(bmi − 25) |
| CKD | −4.1 + 0.055(age − 40) + 1.1 diabetes |
| Prior MI | −4.8 + 0.06(age − 40) + 0.7 diabetes + 0.5 hypertension |
| Heart failure | −4.5 + 0.05(age − 40) + 1.4 prior_mi + 0.6 diabetes + 0.4 hypertension |
| COPD | −4.3 + 0.065(age − 40) |
| Prior stroke | −5.2 + 0.07(age − 40) + 0.8 hypertension + 0.5 diabetes + 0.6 prior_mi |

COPD has no smoking variable; age is a crude proxy. There is no type 1 vs
type 2 diabetes flag, no NYHA class, no ejection fraction, no medication
list, and no pregnancy variable.

### 1.4 Labs

```
egfr = clip(Normal(85, 18) − 0.45(age − 40) − 25 * ckd, 12, 130)
hba1c | diabetes = 1  ~ clip(Normal(7.9, 1.3), 4.4, 13.5)
hba1c | diabetes = 0  ~ clip(Normal(5.5, 0.35), 4.4, 13.5)
```

Both HbA1c branches are drawn so the RNG stream is stable. eGFR can fall
below 30 in patients with `ckd = 0`, and can stay ≥ 30 in patients with
`ckd = 1`. That disagreement is intentional: it is what the template
screener gets wrong.

## 2. Protocols

Three short eligibility sections live in `protocols/`. They are original
text, styled after publicly discussed SGLT2 inhibitor trials (DAPA-HF /
EMPEROR-Reduced for heart failure; DAPA-CKD / EMPA-KIDNEY for CKD;
DECLARE-TIMI 58 / EMPA-REG OUTCOME for type 2 diabetes). They are **not**
copied from any sponsor protocol.

| ID | File | Intent |
|---|---|---|
| `hf-sglt2` | `protocols/heart_failure_sglt2.txt` | Adults 18–85 with heart failure, eGFR ≥ 30; exclude BMI ≥ 40, HbA1c > 10.5%, prior stroke, COPD |
| `ckd-sglt2` | `protocols/ckd_sglt2.txt` | Adults 18–85 with eGFR 20–90 and (diabetes **or** eGFR < 45); exclude heart failure, prior MI, BMI < 18.5 |
| `t2d-sglt2` | `protocols/type2_diabetes_sglt2.txt` | Adults 18–85 with type 2 diabetes, HbA1c 6.5–10.5%, eGFR ≥ 45; exclude BMI ≥ 40, heart failure, prior stroke |

Only fields that exist on the synthetic patient are used. Real protocols
are longer (pregnancy, hepatitis, cancer history, language, investigator
judgement). Those dimensions are out of scope.

## 3. Gold labels

`labeling/gold_rules.py` encodes the protocol intent in Python. It does
**not** call the extractor. `labeling/build_gold_set.py` writes
`data/evaluation_gold_set.csv` (the 500 hold-out rows plus gold columns).

A patient is gold-eligible for `hf-sglt2` iff all of:

- 18 ≤ age ≤ 85
- heart_failure = 1
- eGFR ≥ 30
- BMI < 40
- HbA1c ≤ 10.5
- prior_stroke = 0
- copd = 0

A patient is gold-eligible for `ckd-sglt2` iff all of:

- 18 ≤ age ≤ 85
- 20 ≤ eGFR ≤ 90
- diabetes = 1 **or** eGFR < 45
- heart_failure = 0
- prior_mi = 0
- BMI ≥ 18.5

A patient is gold-eligible for `t2d-sglt2` iff all of:

- 18 ≤ age ≤ 85
- diabetes = 1
- 6.5 ≤ HbA1c ≤ 10.5
- eGFR ≥ 45
- BMI < 40
- heart_failure = 0
- prior_stroke = 0

T2D labels are computed from `gold_rules.py` and are not stored in the
frozen hold-out CSV (hf/ckd columns only).

These labels are deterministic given the CSV. They are not hand-labelled
by a clinician. When an LLM extractor is added, it must be tuned only on
the development split; the hold-out gold set stays frozen.

## 4. Extraction and screening

**Rule-based extractor** (`mcp_server/extractor.py`): splits inclusion vs
exclusion sections, pulls age / eGFR / BMI / HbA1c comparisons and named
conditions, and keeps the source sentence as a citation. `eGFR` (kidney
lab) is matched case-sensitively so that `EGFR` (a gene) is not treated
as kidney function.

**Precise screener**: applies those predicates to the patient record.
Confidence is 0.93, or 0.72 when a value sits within 5% of a threshold.

**Template screener**: replaces lab predicates with binary flags.

| Written rule | Template substitute |
|---|---|
| eGFR ≥ / >  *k* | `ckd = 0` |
| eGFR < / ≤ / between | `ckd = 1` |
| BMI ≥ / >  *k* | `obesity = 1` |
| HbA1c > / ≥ *k* | `diabetes = 1` |

This is the behaviour called out in FDA eligibility guidance as a
criterion that has become “commonly accepted over time or used as a
template across trials” without an objective threshold. Confidence is
fixed at 0.88 (overconfident by construction).

**LLM extractor** (`mcp_server/llm_extract.py`): optional path selected
with `extractor='llm'`. Calls an `LLMClient` (Anthropic by default,
swappable) with a JSON schema matching the criteria model. After the
call, every citation is required to be an exact substring of the
protocol text; paraphrases are rejected. The model is not allowed to
set `extractor`; the server stamps `extractor="llm"`.

**LLM2 extractor** (`extractor='llm2'`): optional second model. Default
provider is OpenAI (`OPENAI_API_KEY`, `OPENAI_MODEL`). Set
`LLM2_PROVIDER=anthropic` and `ANTHROPIC_MODEL_2` for a second Anthropic
model. The project runs without that key. One-shot hold-out scoring:
`evaluation/score_llm2_holdout.py`. It does not rewrite gold or the first
LLM JSON.

This path must be prompt-tuned only on the development split.
`evaluation/tune_llm.py` samples development patients, screens them with
LLM-extracted criteria, and reports accuracy / FNR / error patterns. It
refuses hold-out ids and does not read `evaluation_gold_set.csv`.

The committed hold-out report in `reports/evaluation_report.md` remains
the rule-based precise vs template comparison. A one-shot LLM score on
the same frozen 500 lives in `reports/hf-sglt2_llm.json` and
`reports/ckd-sglt2_llm.json` (`evaluation/score_llm_holdout.py`). That
run does not rewrite gold labels and is not cross-validation.

## 5. Metrics

Computed on the hold-out set only (`evaluation/run_evaluation.py`).
Accuracy, precision, recall, F1 and Brier score use scikit-learn.
Wilson intervals and ECE are implemented in this repo.

- Overall accuracy, precision, recall, F1 (eligible = positive class)
- False-negative rate: truly eligible, predicted ineligible (wrongly shut out)
- Wilson 95% intervals on binomial rates
- Subgroups: sex, race/ethnicity, age band (18–49, 50–64, 65–74, 75+),
  diabetes / CKD / heart failure present vs absent
- Equity gap: max FNR − min FNR among groups with at least 20 true-eligible
  patients
- Calibration: reliability curve and expected calibration error (ECE) on
  `p_eligible` vs gold eligibility; Brier score

`p_eligible` is the screener confidence when the decision is eligible,
and `1 − confidence` when the decision is ineligible. That raw score is
a four-mass schedule (precise: 0.07 / 0.28 / 0.72 / 0.93), not a fitted
probability.

**Isotonic calibration** (`evaluation/recalibrate.py`,
`evaluation/run_calibration.py`) is fit on the **development** split
only (n = 3,000, gold labels computed on the fly). The monotone map is
then applied to hold-out `p_eligible` to report ECE. Hold-out labels are
not used at fit time. Gold files are not rewritten. Eligibility
decisions are unchanged. Template remains a designed overconfident
baseline; its calibrated ECE is still reported separately.

## 6. Limitations

- Fully synthetic patients; simplified logits; no race-conditioned disease risk
- Two short protocols, not a registry of real trials
- Gold labels are rule-based, not clinician-labelled
- Template errors are injected by design, to make equity and calibration
  measurable before an LLM path exists
- No pregnancy, cancer history, HIV, language, or investigator-judgement
  fields, so those common exclusions cannot be tested
- Not for clinical use
