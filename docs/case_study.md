# ProtoScreen: case study

**All patient data in this project are synthetic. ProtoScreen is not for
clinical use, not medical advice, and not a way to decide whether any real
person qualifies for a trial.**

Live demo:
[protoscreen.streamlit.app](https://protoscreen.streamlit.app).
Hold-out numbers and tables:
[README, section 5](../README.md#5-what-i-found).

## The problem in one sentence

A trial protocol can write a numeric lab cut — for example, estimated
kidney function (eGFR) between 20 and 90 — and a screening tool can still
get the decision wrong by replacing that cut with a yes/no disease flag
(“has CKD”). People who meet the number but do not have the flag are
turned away. That is an equity failure: the protocol would have enrolled
them; the screener shuts them out.

U.S. FDA guidance (December 2025) notes that some eligibility criteria
have become “commonly accepted over time or used as a template across
trials” without strong justification. ProtoScreen measures that template
behaviour at the *patient* level, on a cohort that can be published.

## What ProtoScreen is

[LeftOut](https://github.com/efchea1/trial-eligibility-lens) asks which
groups trial rules shut out. ProtoScreen is the counterpart: given a
protocol and a patient record, does the screening *pipeline* apply the
rule accurately, evenly, and with honest confidence?

The pipeline is small and inspectable. Two original SGLT2-style protocol
texts (heart failure and CKD) are parsed into structured criteria. Each
synthetic patient is marked eligible or ineligible. Results are scored
against **gold labels written separately** from the extractor, on a frozen
500-patient hold-out (`SYN-03001`–`SYN-03500`). The headline metrics are
accuracy, **false-negative rate (FNR)** — the share of gold-eligible
patients wrongly marked ineligible — and expected calibration error
(how well “confidence” matches reality).

Every `patient_id` is `SYN-#####`. There is no real PHI in the repository.

## The core finding

Two screening modes share the same extracted text and the same patients:

- **Precise** applies the numeric thresholds the protocol actually wrote
  (eGFR, BMI, HbA1c, age).
- **Template** substitutes binary flags (`ckd`, `obesity`, `diabetes`)
  for those lab cuts — the “template across trials” behaviour.

On the frozen hold-out, the template screener **shuts out most of the
people the protocol would enrol**:

| Protocol | Gold-eligible (of 500) | Template FNR | What that means |
|---|---:|---:|---|
| CKD (`ckd-sglt2`) | 61 | **0.82** | 50 of 61 eligible patients missed |
| Heart failure (`hf-sglt2`) | 13 | **0.85** | 11 of 13 eligible patients missed |

Template *accuracy* on heart failure still looks high (0.978), because
almost everyone in the cohort is truly ineligible. Accuracy hides the
harm. FNR does not.

Where the CKD misses come from is specific, not mysterious. The template
replaces “eGFR between 20 and 90” with `ckd = 1`. Among gold-eligible
patients who *have* the CKD flag, template FNR is 0.00 (11/11 found).
Among gold-eligible patients *without* the flag, template FNR is 1.00
(50/50 missed). A checkbox is not the same as the number the protocol
wrote. Patients can have eGFR in range without a CKD flag, and the
generator is built so that disagreement can happen — that is the point
of the baseline.

**Precise screening recovers gold** on this frozen set: accuracy 1.000
and FNR 0.0 on both protocols. An LLM extractor (`extractor='llm'`,
schema-constrained, citations must be exact spans of the protocol),
followed by the same precise screener, matches that result on a **single**
hold-out score — not cross-validation, and gold labels were not
relabelled. Rule-based extraction remains the default.

## How to read the numbers

These figures are a software benchmark, not a claim about real trials or
real patients. Disease models in the generator are race-blind, so race
gaps cannot be read as prevalence differences. Heart-failure gold-eligible
n = 13 on hold-out, so subgroup equity claims on that protocol are
underpowered. Calibration of `p_eligible` is a separate story: raw
confidence is a fixed schedule; isotonic regression fit on development
only brings hold-out ECE near zero without changing who is eligible.

Full tables, Wilson intervals, and plots live in
[README section 5](../README.md#5-what-i-found)
and [`reports/evaluation_report.md`](../reports/evaluation_report.md).
Methods, seeds, and limitations:
[`docs/methods.md`](methods.md).

## Try it

The [live Streamlit demo](https://protoscreen.streamlit.app) uses the same
extract and screen tools as the MCP server. It loads development patients
only (`SYN-00001`–`SYN-03000`) and does not score the frozen 500. Pick a
protocol, compare rule-based vs LLM on one patient, and read the committed
hold-out FNR charts in context. Rule-based screening runs without an API
key.

ProtoScreen is Apache-2.0 evaluation software. It cannot tell anyone
whether they qualify for a trial. Only the trial team can decide that.
