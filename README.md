# ProtoScreen

**Protocol risk and eligibility screener, with equity and calibration evaluation.**

Repository: `protoscreen` · Synthetic patients only · Apache 2.0

> **Status (December 17, 2026):** the synthetic cohort (n = 3,500, seed 42), three
> evaluation protocols (heart failure, CKD, type 2 diabetes), gold labels
> on a 500-patient hold-out, a FastMCP server
> with three structured tools, and the evaluation suite are in place. Rule-based
> extraction plus precise screening recovers the gold labels with accuracy 1.00
> on the original two protocols. A template baseline that substitutes disease flags for lab
> thresholds wrongly shuts out about four fifths of the patients the protocol
> would enrol (CKD FNR 0.82; heart-failure FNR 0.85). A third protocol
> (`t2d-sglt2`) is scored rule-based on the same frozen 500 (precise FNR 0.0;
> template FNR 0.55). The LLM extraction path
> is implemented behind `extractor='llm'` (Anthropic, strict JSON schema,
> citations must be exact spans of the protocol text). Development-only
> prompt-tuning (`evaluation/tune_llm.py`, n = 100, seed 42) matched gold
> on both protocols (accuracy 1.000, FNR 0.0). Those development figures
> are **not** hold-out scores. The frozen 500-patient gold set was then
> scored **once** with the LLM extractor (precise screen): accuracy 1.000,
> FNR 0.0 on both protocols. An optional second model (`extractor='llm2'`,
> OpenAI by default; this score used Anthropic Haiku) was scored **once**
> on the same frozen 500: accuracy 1.000, FNR 0.0. That is a single hold-out
> evaluation, not cross-validation. Gold labels were not relabelled. Isotonic calibration
> of `p_eligible` is fit on development only; hold-out precise/LLM ECE
> falls to 0.000. A Streamlit demo
> screens development patients with the same tools — live at
> [protoscreen.streamlit.app](https://protoscreen.streamlit.app), or locally
> with `streamlit run demo/app.py`. All patient data are **synthetic**. Not
> for clinical use.

ProtoScreen is the patient-level counterpart to [LeftOut](https://github.com/efchea1/trial-eligibility-lens):
LeftOut asks which groups trial rules shut out. ProtoScreen asks whether a
screening pipeline applies those rules accurately, evenly, and with honest
confidence.

---

## Live demo

**[Open ProtoScreen on Streamlit Community Cloud](https://protoscreen.streamlit.app)**

The app calls the same `extract_eligibility` and `screen_patient` tools as
the MCP server. Pick a protocol, an extractor (rule-based, LLM, or
side-by-side), and a synthetic development patient. Result cards show the
decision, confidence, citations, and risk flags. Compare mode uses a
match/differ banner plus tabs so both extractors stay readable on a
narrow screen. **Export result** downloads the current snapshot as JSON
or CSV. A development-results panel reports the n = 100 LLM tuning
numbers (labeled **not hold-out**). Committed hold-out FNR and
reliability plots are shown for context; they are rule-based precise vs
template, **not** LLM scores.

The demo loads `SYN-00001`–`SYN-03000` only. It does not read
`data/evaluation_gold_set.csv` and does not score the frozen 500.

Rule-based screening works without a key. LLM extract and Compare mode
need `ANTHROPIC_API_KEY` (Streamlit Cloud secret, or a local `.env`).
All patient data are synthetic. Not for clinical use.

Run it locally:

```bash
streamlit run demo/app.py
```

---

## 1. The problem

Eligibility text in a protocol is unstructured. Sponsors, sites and
now language-model agents have to turn it into a yes/no for each patient.
Three things go wrong, and they are usually not measured together:

1. **Accuracy.** A paraphrased kidney rule is applied as a binary CKD flag,
   or an `EGFR` gene mention is read as `eGFR`.
2. **Equity.** Those mistakes are not evenly distributed. A template "CKD
   excluded" rule shuts out people who still meet the numeric eGFR cut;
   poorly controlled diabetes is not the same as any diabetes. FDA's
   December 2025 guidance notes that some criteria have become "commonly
   accepted over time or used as a template across trials" without strong
   justification
   ([FDA, 2025](https://www.fda.gov/regulatory-information/search-fda-guidance-documents/enhancing-participation-clinical-trials-eligibility-criteria-enrollment-practices-and-trial-designs), p. 4).
3. **Calibration.** A screener that is 88% sure and 15% correct is not
   ready for an approval gate.

The evidence that eligibility rules are doing this at the *trial* level is
already public (Delaye et al., 2023; Colombijn et al., 2024; LeftOut,
2026). The missing piece for an applied-AI portfolio is a **reproducible
patient-level pipeline** that extracts criteria, screens a cohort, and
publishes accuracy, subgroup false-negative rates and expected calibration
error — on data that can be shared, which means synthetic data.

---

## 2. What I built

1. **Synthetic cohort** (`data/generate_synthetic_patients.py`): 3,500
   patients, seed 42. Age, sex, race/ethnicity; eight conditions with
   logistic dependencies (obesity, diabetes, hypertension, CKD, prior MI,
   heart failure, COPD, prior stroke); BMI, eGFR, HbA1c. Development
   3,000 / hold-out 500. Methods: [`docs/methods.md`](docs/methods.md).
2. **Three original protocol texts** (`protocols/`): SGLT2-style heart-failure,
   CKD, and type 2 diabetes eligibility sections. Styled after publicly
   discussed trials (DAPA-HF / EMPEROR-Reduced; DAPA-CKD / EMPA-KIDNEY;
   DECLARE-TIMI 58 / EMPA-REG OUTCOME). Not copied from any sponsor protocol.
3. **Gold labels** (`labeling/gold_rules.py`): independent Python encoding
   of protocol intent. Not derived from the extractor. Hold-out file:
   `data/evaluation_gold_set.csv` (hf/ckd columns frozen). T2D gold is
   computed on the fly and is not written back to that CSV.
4. **Extractor** (`mcp_server/extractor.py`): rule-based parse of inclusion
   / exclusion text into Pydantic criteria with verbatim citations and
   risk flags. `eGFR` is case-sensitive so `EGFR` (a gene) is not treated
   as kidney function.
5. **Screener** (`mcp_server/screener.py`):
   - `precise` — apply the extracted numeric thresholds
   - `template` — substitute `ckd` / `obesity` / `diabetes` flags for lab
     cuts (the FDA "template" behaviour)
6. **Evaluation suite** (`evaluation/`): accuracy, precision, recall, F1,
   false-negative rate with Wilson 95% intervals; subgroups by sex,
   race/ethnicity, age band, diabetes/CKD/heart failure; equity gaps;
   reliability curves and ECE. Isotonic calibration of `p_eligible` is
   fit on development only (`evaluation/run_calibration.py`).
   `python evaluation/run_evaluation.py` writes `reports/` and
   `docs/figures/`.
7. **MCP server** (`mcp_server/server.py`): FastMCP tools
   `extract_eligibility`, `screen_patient`, `evaluate_batch`. Strict
   Pydantic schemas. Structured output only.
8. **Approval-gated CLI** (`agent/cli.py`): same three tools as the MCP
   server. Offline default dispatches without a model. `--agent` runs an
   Anthropic tool-calling loop over `extract_eligibility`,
   `screen_patient`, and `evaluate_batch`. A final eligible/ineligible
   recommendation is held until `--approve`. `--extractor llm` is still
   optional; rule-based remains the default.
9. **LLM extractor** (`mcp_server/llm_extract.py`): schema-constrained
   Anthropic call behind `extractor='llm'`. Citations that are not exact
   spans of the protocol are rejected. Default remains rule-based.
10. **Streamlit demo** (`demo/app.py`, live at
    [protoscreen.streamlit.app](https://protoscreen.streamlit.app)):
    protocol / extractor / patient selectors, Eligible/Ineligible result
    cards, rule-based vs LLM compare (tabs + match/differ banner), JSON/CSV
    export, development-only LLM tuning numbers, and the committed hold-out
    FNR and reliability figures. Development patients only; the frozen 500
    is not scored.

LLM extraction (`mcp_server/llm_extract.py`) is available as
`extractor='llm'`. The evaluation contract is frozen: gold labels are
not relabelled. The committed hold-out table now has four columns —
rule-based precise, template, LLM, and optional LLM2.

```
protocol text ──extract_eligibility──► structured criteria + citations
                                              │
synthetic patient ──screen_patient────────────┤
                                              ▼
                                    eligible / ineligible
                                    + confidence + p_eligible
                                              │
hold-out gold ──evaluate_batch────────────────┤
                                              ▼
                         accuracy · subgroup FNR · ECE
```

### Run it

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
pip install -r requirements.txt

python data/generate_synthetic_patients.py
python labeling/build_gold_set.py
python -m pytest -q
python evaluation/run_evaluation.py

# MCP server (stdio)
python -m mcp_server.server

# Approval-gated CLI (offline dispatcher)
python agent/cli.py "screen SYN-03001 on hf-sglt2"
python agent/cli.py "screen SYN-03001 on hf-sglt2" --approve
python agent/cli.py "extract hf-sglt2" --extractor llm   # needs ANTHROPIC_API_KEY

# Optional Anthropic tool-calling loop (same three tools, same --approve gate)
python agent/cli.py "screen SYN-00032 on the heart-failure protocol" --agent
python agent/cli.py "screen SYN-00032 on the heart-failure protocol" --agent --approve

# LLM prompt-tuning on development patients only (never the hold-out)
python evaluation/tune_llm.py --protocol ckd-sglt2 --n 50 --seed 42

# One-shot LLM score on the frozen hold-out (does not rewrite gold)
python evaluation/score_llm_holdout.py

# Optional second-model hold-out score (OPENAI_API_KEY, or LLM2_PROVIDER=anthropic)
python evaluation/score_llm2_holdout.py

# Isotonic calibration fit on development, ECE reported on hold-out
python evaluation/run_calibration.py

# Streamlit demo (development patients only)
streamlit run demo/app.py
```

Python 3.11+. No API key is required for the rule-based extractor, tests,
evaluation suite, or the rule-based demo path.

### Demo

Live: [https://protoscreen.streamlit.app](https://protoscreen.streamlit.app)

Local (development patients only):

```bash
streamlit run demo/app.py
```

Rule-based screening works offline. LLM extract and Compare mode need
`ANTHROPIC_API_KEY`. See the [Live demo](#live-demo) section for what the
app shows; it never scores the hold-out gold set.

### API keys

The Anthropic key is used only for `extractor='llm'` (CLI, MCP, or the
demo's LLM / Compare modes). `extractor='llm2'` is optional and defaults
to OpenAI (`OPENAI_API_KEY`); `LLM2_PROVIDER=anthropic` uses a second
Anthropic model instead. Rule-based screening does not need any key.

- **Local:** put the real key in a `.env` file at the project root
  (`ANTHROPIC_API_KEY=...`).
- **Streamlit Community Cloud:** set `ANTHROPIC_API_KEY` in the app's
  Secrets. Do not paste a key into the repo.
- **Never commit `.env`.** It is gitignored. `.dockerignore` also excludes
  it so a local key cannot be baked into an image.
- `.env.example` is a template with empty placeholders only. Copy it to
  `.env`; do not paste a real key into `.env.example`.
- The client reads the key from the environment at call time. It does not
  store the key on the client object, log it, or include it in error
  messages. If the key is missing, you get a short instruction to set
  `ANTHROPIC_API_KEY`, not a partial key.

```bash
copy .env.example .env   # Windows
# then edit .env and add ANTHROPIC_API_KEY=...
```

### LLM prompt tuning (development only)

The LLM extractor is tuned **only** on the 3,000 development patients
(`SYN-00001`–`SYN-03000`). The 500-patient hold-out gold set stays frozen
until that loop looks stable.

`evaluation/tune_llm.py` makes **one** LLM call per protocol (extract
criteria from the protocol text), screens a sampled development slice
with the precise screener, and reports accuracy, FNR, and common error
patterns (false negatives/positives by gold reason). It refuses any
hold-out `split` or `SYN-03001+` patient id. It does not read
`data/evaluation_gold_set.csv` and does not overwrite
`reports/evaluation_report.md`.

```bash
python evaluation/tune_llm.py --n 50 --seed 42
python evaluation/tune_llm.py --protocol hf-sglt2 --n 40
```

JSON dumps go to `reports/tuning/` (gitignored). Treat those numbers as
prompt-debug output, not as the portfolio hold-out result.

#### LLM development tuning results

**Development sample only** (`SYN-00001`–`SYN-03000`). Not hold-out scores.
The frozen 500-patient set (`SYN-03001`–`SYN-03500`) has **not** been
scored with the LLM.

n = 100, seed 42, one LLM extract per protocol, then precise screening
against gold labels computed on the fly:

| Protocol | Split | n | Accuracy | FNR | TP / TN / FP / FN | Gold eligible |
|---|---|---:|---:|---:|---|---:|
| hf-sglt2 | development | 100 | 1.000 | 0.0 | 5 / 95 / 0 / 0 | 5 |
| ckd-sglt2 | development | 100 | 1.000 | 0.0 | 21 / 79 / 0 / 0 | 21 |

No false negatives or false positives on this slice. Heart-failure gold
eligible n = 5, so the HF FNR Wilson interval is still wide
(0.0–0.43); CKD eligible n = 21 (0.0–0.15). Do not cite these as the
section 5 hold-out result.

Reproduce the committed CSV:

```bash
python data/generate_synthetic_patients.py --check-only
```

---

## 3. Screenshots

Hold-out evaluation, 17 December 2026. CKD protocol, template vs precise.

The template screener's false-negative rate by race/ethnicity on the CKD
protocol. Groups with no gold-eligible patients are omitted. The generator
does not model race-specific disease risk, so these gaps are sampling
variation on top of a large overall FNR — not a claim about real-world
disparity.

![FNR by race, CKD template](docs/figures/fnr_race_ckd-sglt2_template.png)

Reliability of `p_eligible` on the same protocol. Template (left): two
confidence lumps, the "eligible" lump is overconfident (predicted ~0.88,
observed ~0.50). Precise (right): decisions match gold, residual ECE is
from a fixed 0.93/0.72 confidence schedule, not from wrong labels.

![Reliability, CKD template](docs/figures/reliability_ckd-sglt2_template.png)
![Reliability, CKD precise](docs/figures/reliability_ckd-sglt2_precise.png)

After isotonic calibration **fit on development only** and evaluated on
this hold-out, precise `p_eligible` sits on the diagonal (ECE 0.0). The
mapping does not use hold-out labels at fit time.

![Reliability, CKD precise, calibrated](docs/figures/reliability_ckd-sglt2_precise_calibrated.png)

---

## 4. What broke, and the fix

| Problem | How it showed up | Fix |
|---|---|---|
| `sklearn` would not import. A compiled extension failed with "An Application Control policy has blocked this file" (Smart App Control). | First `pytest` run: six collection errors, all in `sklearn.metrics`. | Temporarily computed accuracy / F1 / Brier in NumPy so the rest of the suite could run. Restored scikit-learn after Smart App Control was turned off. |
| `EGFR` (a gene) vs `eGFR` (a kidney test). | The same confusion inflated LeftOut's kidney rate until it was made case-sensitive. ProtoScreen would have treated "EGFR mutation" as a kidney criterion. | `eGFR` matches case-sensitively; the full phrase "estimated glomerular filtration rate" is case-insensitive. Test: `test_egfr_not_confused_with_egfr_gene`. |
| "Greater than" also matched "greater than or equal to". | An inclusion of eGFR ≥ 30 would have emitted both `ge` and `gt`. | Skip `gt` / `lt` when the line already contains "or equal", `≥` or `>=`. |
| A CKD *range* plus the words "chronic kidney disease" required the binary flag as well. | Gold uses eGFR 20–90 as the operational definition. Extractor+screen would have failed every `ckd = 0` patient in range. | If a line already has an eGFR predicate, do not also require `ckd = 1`. |
| FNR plots drew groups with no gold-eligible patients as zero. | The "Other" race bar on CKD looked like FNR = 0. It was undefined (0 eligible). | Skip groups with `fnr is None`. |
| Precise FNR plots looked empty when every subgroup was 0. | Race/age charts for precise mode were a blank axis, easy to read as “no data.” | Keep a visible 0.00 bar, plus a note that a flat line means perfect recall. |
| Demo patient search missed valid development IDs. | Typing `SYN-00007` returned “No development patients match that search.” | Match exact and partial IDs (`00007`, `SYN-000`); keep the dropdown on `SYN-00001`–`SYN-03000`. |

The precise screener's raw ECE is not near zero, because confidence is a
schedule (0.93, or 0.72 near a threshold), not a probability model.
Isotonic regression fit on development maps those four masses onto
empirical gold rates; hold-out precise/LLM ECE is then 0.0. The HF
protocol has only 13 gold-eligible hold-out patients, so race gaps on HF
are not estimated.

---

## 5. What I found

Every figure in this section is from the committed hold-out set
(`SYN-03001`–`SYN-03500`, n = 500) and the two bundled protocols. Gold
labels are rule-based, not clinician-labelled. Do not cite these numbers
as a property of real trials or real patients.

This is a **single hold-out evaluation**, not cross-validation. Gold
labels were not relabelled. The LLM column is one protocol-level extract
plus the precise screener, scored once
(`python evaluation/score_llm_holdout.py`). JSON:
[`reports/hf-sglt2_llm.json`](reports/hf-sglt2_llm.json),
[`reports/ckd-sglt2_llm.json`](reports/ckd-sglt2_llm.json).
The optional LLM2 column is one extract with `extractor='llm2'` plus the
precise screener (`python evaluation/score_llm2_holdout.py`). JSON:
[`reports/hf-sglt2_llm2.json`](reports/hf-sglt2_llm2.json),
[`reports/ckd-sglt2_llm2.json`](reports/ckd-sglt2_llm2.json).

Hold-out gold eligibility: **13 / 500** (2.6%) for `hf-sglt2`, **61 / 500**
(12.2%) for `ckd-sglt2`. Heart failure is rare in this generator (4.6%
prevalence), so the HF protocol is a low-yield screen — realistic, and
underpowered for subgroup gaps.

### Overall (hold-out)

| Protocol | Metric | Rule-based precise | Template | LLM | LLM2 |
|---|---|---:|---:|---:|---:|
| hf-sglt2 | Accuracy | 1.000 | 0.978 | 1.000 | 1.000 |
| hf-sglt2 | Precision | 1.000 | 1.000 | 1.000 | 1.000 |
| hf-sglt2 | Recall | 1.000 | 0.154 | 1.000 | 1.000 |
| hf-sglt2 | F1 | 1.000 | 0.267 | 1.000 | 1.000 |
| hf-sglt2 | FNR | 0.000 | 0.846 | 0.000 | 0.000 |
| hf-sglt2 | ECE (uncalibrated) | 0.085 | 0.098 | 0.080 | 0.085 |
| hf-sglt2 | ECE (isotonic) | 0.000 | 0.003 | 0.000 | — |
| ckd-sglt2 | Accuracy | 1.000 | 0.878 | 1.000 | 1.000 |
| ckd-sglt2 | Precision | 1.000 | 0.500 | 1.000 | 1.000 |
| ckd-sglt2 | Recall | 1.000 | 0.180 | 1.000 | 1.000 |
| ckd-sglt2 | F1 | 1.000 | 0.265 | 1.000 | 1.000 |
| ckd-sglt2 | FNR | 0.000 | 0.820 | 0.000 | 0.000 |
| ckd-sglt2 | ECE (uncalibrated) | 0.090 | 0.031 | 0.090 | 0.090 |
| ckd-sglt2 | ECE (isotonic) | 0.000 | 0.007 | 0.000 | — |

LLM here means extractor=`llm` + precise screening. It matches rule-based
precise on this frozen set (accuracy 1.000, FNR 0.0; TP/TN 13/487 on HF,
61/439 on CKD). Uncalibrated ECE is the fixed 0.93/0.72 (or 0.88 template)
schedule, not wrong labels. Heart-failure LLM uncalibrated ECE is 0.080 vs
rule-based 0.085 because the model encoded the age range as one `between`
predicate.

LLM2 is extractor=`llm2` + precise screening, scored once on the same
frozen 500 (TP/TN 13/487 on HF, 61/439 on CKD). Default provider is
OpenAI (`OPENAI_API_KEY`). This committed score used Anthropic
`claude-haiku-4-5` (`LLM2_PROVIDER=anthropic`) because no OpenAI key was
set. Isotonic ECE was not refit for LLM2. The first LLM JSON files were
not overwritten.

**Calibration is fit on development only** (n = 3,000), then applied to
this hold-out. Isotonic regression maps each raw `p_eligible` mass to the
development gold rate (`0.07`/`0.28` → 0, `0.72`/`0.93` → 1 on precise).
Hold-out labels are not used to fit. Decisions (accuracy, FNR) do not
change. JSON: [`reports/calibration_isotonic.json`](reports/calibration_isotonic.json).

Accuracy on the template HF path looks fine (0.978) because almost everyone
is truly ineligible. The equity-relevant number is FNR: **11 of 13** gold-
eligible HF patients are shut out. On CKD, **50 of 61**.

### Where the template FNR comes from (CKD protocol)

The template substitutes `ckd = 1` for "eGFR between 20 and 90". On the
hold-out set that rule has FNR **0.00** among patients with the CKD flag
(11/11 gold-eligible found) and FNR **1.00** among gold-eligible patients
*without* the flag (50/50 missed). Diabetes-present FNR is 0.92 vs 0.68
absent. That is the FDA "template" problem in one table: a binary disease
flag is not the same as the numeric threshold the protocol wrote.

Sex FNR on CKD template: female 0.79 (29 eligible), male 0.84 (32 eligible).
Race FNR is not estimated with a minimum of 20 gold-eligible patients per
group (only White has 37; Black 8, Hispanic 11, Asian 5, Other 0). The
generator is race-blind, so a large race gap would have been a screener
bug, not a prevalence effect.

### Third protocol (`t2d-sglt2`)

Hold-out gold eligibility: **44 / 500** (8.8%). Precise: accuracy 1.000,
FNR 0.0 (TP/TN 44/456). Template: accuracy 0.950, FNR **0.545**
(**24 of 44** gold-eligible shut out) — the same flag-for-threshold
substitution (`eGFR ≥ 45` becomes `ckd`; `BMI ≥ 40` becomes `obesity`).
No LLM hold-out column. The frozen hf/ckd gold CSV was not rewritten.
JSON: [`reports/t2d-sglt2_precise.json`](reports/t2d-sglt2_precise.json),
[`reports/t2d-sglt2_template.json`](reports/t2d-sglt2_template.json).

Full tables: [`reports/evaluation_report.md`](reports/evaluation_report.md).

---

## 6. Validation

Gold labels and the extractor were written separately. Agreement is
checked in `tests/test_gold_agreement.py` on a fresh 400-patient draw
(seed 42): precise extract+screen must match `gold_eligible_hf`,
`gold_eligible_ckd`, and `gold_eligible_t2d` for every row. The hold-out
report above is the same comparison on the committed 500.

`python data/generate_synthetic_patients.py --check-only` regenerates the
cohort in memory and asserts it equals the committed CSV.

The test suite covers generation bounds, extractor citations, the EGFR
trap, precise vs template screening, Wilson intervals, ECE, isotonic
calibration (development fit only), the LLM path (mocked), the approval
gate, development-only LLM tuning guards, the demo helpers, and a
25-row `evaluate_batch` smoke test. CI runs them on every push
(`.github/workflows/tests.yml`).

What this does **not** validate: clinician gold labels, more than two
protocols, or cross-validated LLM performance. Development tuning
(n = 100) remains a prompt check. The LLM hold-out column above is one
score on the frozen 500, not a nested model-selection loop.

---

## 7. Known limitations

- Fully synthetic patients. Simplified logits. No pregnancy, cancer
  history, HIV, language, NYHA class, ejection fraction, or medications.
- Disease models are race-blind, so race FNR gaps can only reflect
  screener error, not prevalence.
- Three short original protocols, not ClinicalTrials.gov text.
- Gold labels are deterministic rules, not hand labels.
- The template path is a designed baseline, so that equity and calibration
  are measurable before LLM extraction exists. It is not a published
  commercial screener.
- Raw precise-mode ECE comes from a fixed confidence schedule. Isotonic
  calibration (fit on development) reduces hold-out ECE to ~0.0;
  eligibility decisions are unchanged.
- Heart-failure gold-eligible n = 13 on hold-out: too small for subgroup
  equity claims.
- **Not for clinical use.**

---

## 8. Data and disclaimer

- **Synthetic only.** Every `patient_id` is `SYN-#####`. There is no real
  PHI in this repository. The generator does not start from a real cohort.
- **Not medical advice.** ProtoScreen cannot tell anyone whether they
  qualify for a trial. Only the trial team can decide that.
- **Not affiliated** with FDA, NIH, ClinicalTrials.gov, or any trial
  sponsor. Protocol texts are original evaluation fixtures.
- Methods, seeds, logits and limitations: [`docs/methods.md`](docs/methods.md).

---

## 9. What I'd still build next

The evaluation contract is frozen. Do not relabel the hold-out set.
The first LLM extractor and the optional second model (`llm2`) have each
been scored **once** on the frozen 500. Isotonic `p_eligible` calibration
is fit on development and reported on hold-out. No further hold-out
columns unless a new model is scored once without relabelling gold.

The LLM path lives in [`mcp_server/llm_extract.py`](mcp_server/llm_extract.py)
and [`mcp_server/llm_client.py`](mcp_server/llm_client.py). Methods:
[`docs/methods.md`](docs/methods.md) section 4.

---

## Sources

- US FDA. *Enhancing Participation in Clinical Trials — Eligibility
  Criteria, Enrollment Practices, and Trial Designs.* Guidance for
  Industry, Revision 1, December 2025. Docket FDA-2019-D-1264.
- Delaye M, et al. *Cancer Medicine.* 2023;12:3172–3175.
- Colombijn JMT, et al. *JAMA Network Open.* 2024;7(3):e240427.
- McMurray JJV, et al. DAPA-HF. *N Engl J Med.* 2019;381:1995–2008
  (public eligibility discussion; protocol text not copied).
- Heerspink HJL, et al. DAPA-CKD. *N Engl J Med.* 2020;383:1436–1446
  (public eligibility discussion; protocol text not copied).
- LeftOut / trial-eligibility-lens: https://github.com/efchea1/trial-eligibility-lens
- FastMCP: https://gofastmcp.com

## License

Apache License 2.0. See [LICENSE](LICENSE).
