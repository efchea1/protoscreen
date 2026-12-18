"""ProtoScreen Streamlit demo.

Interactive extract + screen over the same MCP tools as the CLI. The
patient selector is the **development** split only. This app does not
read the hold-out gold CSV, does not run cohort evaluation, and does
not score or modify the 500-patient hold-out set.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
import streamlit as st

from labeling.gold_rules import (
    gold_eligible_ckd,
    gold_eligible_hf,
    gold_eligible_t2d,
    gold_reason_ckd,
    gold_reason_hf,
    gold_reason_t2d,
)
from mcp_server.env import MissingAPIKeyError, load_env
from mcp_server.paths import FIGURES_DIR, GOLD_ELIGIBLE_COLUMN, load_protocol_text
from mcp_server.schemas import PATIENT_FIELDS, EligibilityCriteria, PatientProfile, ScreeningResult
from mcp_server.tools import extract_protocol, screen_one

DISCLAIMER = "All patient data is synthetic. Not for clinical use."

PROTOCOL_OPTIONS = {
    "hf-sglt2": "Heart failure SGLT2",
    "ckd-sglt2": "CKD SGLT2",
    "t2d-sglt2": "Type 2 diabetes SGLT2",
}

# Committed development-only LLM tuning (n=100, seed 42). Not hold-out scores.
DEV_TUNING = [
    {
        "protocol": "hf-sglt2",
        "split": "development",
        "n": 100,
        "accuracy": 1.000,
        "fnr": 0.0,
        "tp_tn_fp_fn": "5 / 95 / 0 / 0",
        "gold_eligible": 5,
    },
    {
        "protocol": "ckd-sglt2",
        "split": "development",
        "n": 100,
        "accuracy": 1.000,
        "fnr": 0.0,
        "tp_tn_fp_fn": "21 / 79 / 0 / 0",
        "gold_eligible": 21,
    },
]

N_DEVELOPMENT = 3000
_DASH_CHARS = ("-", "\u2010", "\u2011", "\u2012", "\u2013", "\u2014", "\u2212", "_", " ", ".")


def _fold_patient_query(text: str) -> str:
    """Uppercase and strip hyphens/spaces so SYN-00007, syn00007, and 00007 match."""
    folded = str(text).strip().upper()
    for char in _DASH_CHARS:
        folded = folded.replace(char, "")
    return folded


def _development_patient_number(patient_id: str) -> int | None:
    token = str(patient_id).strip()
    if "-" not in token:
        digits = "".join(ch for ch in token if ch.isdigit())
        if not digits:
            return None
        number = int(digits)
        return number if 1 <= number <= N_DEVELOPMENT else None
    try:
        number = int(token.split("-")[1])
    except (IndexError, ValueError):
        return None
    if 1 <= number <= N_DEVELOPMENT:
        return number
    return None


def filter_development_patient_ids(patient_ids: list[str], query: str) -> list[str]:
    """Match exact or partial development IDs (SYN-00001–SYN-03000). Hold-out IDs never match."""
    needle = _fold_patient_query(query)
    matched: list[str] = []
    for raw in patient_ids:
        pid = str(raw).strip()
        if _development_patient_number(pid) is None:
            continue
        if not needle:
            matched.append(pid)
            continue
        folded_id = _fold_patient_query(pid)
        if needle in folded_id or folded_id in needle:
            matched.append(pid)
    return matched


CONDITION_LABELS = (
    ("heart_failure", "HF"),
    ("ckd", "CKD"),
    ("diabetes", "T2D"),
    ("obesity", "obesity"),
    ("hypertension", "HTN"),
    ("prior_mi", "prior MI"),
    ("prior_stroke", "prior stroke"),
    ("copd", "COPD"),
)

_CSS = """
<style>
    .block-container { padding-top: 2.75rem; padding-bottom: 3rem; max-width: 1180px; }
    footer { visibility: hidden; }
    .disclaimer-banner {
        display: block;
        width: 100%;
        box-sizing: border-box;
        margin: 0.35rem 0 0.85rem 0;
        padding: 0.7rem 0.95rem;
        background: #F7F1DE;
        color: #5C4A16;
        border: 1px solid #E2D4A3;
        border-radius: 8px;
        font-weight: 600;
        line-height: 1.45;
        white-space: normal;
        overflow: visible;
        overflow-wrap: anywhere;
        word-break: break-word;
    }
    div[data-testid="stAlert"] {
        white-space: normal !important;
        overflow: visible !important;
    }
    div[data-testid="stAlert"] [data-testid="stMarkdownContainer"],
    div[data-testid="stAlert"] p,
    div[data-testid="stAlert"] span {
        white-space: normal !important;
        overflow: visible !important;
        text-overflow: unset !important;
        overflow-wrap: anywhere !important;
        word-break: break-word !important;
        line-height: 1.45 !important;
    }
    .badge-eligible, .badge-ineligible {
        display: inline-block;
        padding: 0.38rem 0.95rem;
        border-radius: 999px;
        font-weight: 750;
        font-size: 1.08rem;
        letter-spacing: 0.04em;
        text-transform: uppercase;
    }
    .badge-eligible { background: #064E3B; color: #D1FAE5; }
    .badge-ineligible { background: #7F1D1D; color: #FECACA; }
    .agree-pill, .differ-pill {
        display: inline-block;
        margin-left: 0.45rem;
        padding: 0.15rem 0.55rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 650;
        vertical-align: middle;
    }
    .agree-pill { background: #ECFDF5; color: #065F46; }
    .differ-pill { background: #FEF3C7; color: #92400E; }
    .flag-chip {
        display: inline-block;
        background: #E8EEF4;
        color: #1F4E79;
        padding: 0.12rem 0.5rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        margin: 0.1rem 0.18rem 0.1rem 0;
    }
</style>
"""


def load_demo_cohort() -> pd.DataFrame:
    """Development patients only. Never opens the hold-out gold CSV."""
    from labeling.gold_rules import add_gold_labels
    from mcp_server.cohort import load_patients

    frame = add_gold_labels(load_patients(split="development"))
    if "split" in frame.columns and (frame["split"] != "development").any():
        raise RuntimeError("Demo cohort must be development-only")
    numbers = frame["patient_id"].map(lambda pid: int(str(pid).split("-")[1]))
    if (numbers > 3000).any():
        raise RuntimeError("Demo cohort leaked hold-out patient ids")
    frame["label"] = frame.apply(patient_label, axis=1)
    return frame


def row_to_patient(row: pd.Series) -> PatientProfile:
    return PatientProfile.model_validate({field: row[field] for field in PATIENT_FIELDS})


def gold_for_row(row: pd.Series, protocol_id: str) -> tuple[bool, str]:
    """Independent development gold for one row. Does not read the hold-out CSV."""
    if protocol_id == "hf-sglt2":
        return bool(gold_eligible_hf(row)), gold_reason_hf(row)
    if protocol_id == "ckd-sglt2":
        return bool(gold_eligible_ckd(row)), gold_reason_ckd(row)
    if protocol_id == "t2d-sglt2":
        return bool(gold_eligible_t2d(row)), gold_reason_t2d(row)
    raise ValueError(f"Unknown protocol_id {protocol_id!r}")


def screen_with_extractor(
    patient: PatientProfile,
    protocol_id: str,
    extractor: str,
    mode: str = "precise",
    criteria: EligibilityCriteria | None = None,
) -> tuple[ScreeningResult, EligibilityCriteria]:
    if criteria is None:
        criteria = extract_protocol(protocol_id, extractor=extractor)
    return screen_one(patient, criteria, mode=mode), criteria


def patient_label(row: pd.Series) -> str:
    bits = [name for field, name in CONDITION_LABELS if int(row[field]) == 1]
    flags = ", ".join(bits) if bits else "no condition flags"
    sex = str(row["sex"])[0]
    return f"{row['patient_id']}  ·  {int(row['age'])}{sex}  ·  eGFR {float(row['egfr']):.0f}  ·  {flags}"


def _try_llm_criteria(protocol_id: str) -> tuple[EligibilityCriteria | None, Exception | None]:
    ok_key = f"llm_criteria::{protocol_id}"
    err_key = f"llm_error::{protocol_id}"
    if ok_key in st.session_state:
        return st.session_state[ok_key], None
    if err_key in st.session_state:
        return None, st.session_state[err_key]
    try:
        with st.spinner("Extracting eligibility with the LLM (one call per protocol)…"):
            criteria = extract_protocol(protocol_id, extractor="llm")
    except Exception as exc:  # noqa: BLE001 — surface any LLM failure in the card
        st.session_state[err_key] = exc
        return None, exc
    st.session_state[ok_key] = criteria
    return criteria, None


def _clear_llm_cache(protocol_id: str) -> None:
    st.session_state.pop(f"llm_criteria::{protocol_id}", None)
    st.session_state.pop(f"llm_error::{protocol_id}", None)


def _render_disclaimer() -> None:
    st.markdown(
        f'<div class="disclaimer-banner">{DISCLAIMER}</div>',
        unsafe_allow_html=True,
    )


def _render_about() -> None:
    with st.expander("About ProtoScreen"):
        st.markdown(
            """
- **Patient-level screening, measured.** Extracts eligibility from protocol
  text, screens a synthetic patient, and reports a decision with citations
  and confidence — then evaluates accuracy, subgroup false-negative rate,
  and calibration.
- **Rule-based is the default.** The LLM path (`extractor='llm'`) is
  schema-constrained and rejects citations that are not exact spans of the
  protocol. Compare both on the same patient without relabelling gold.
- **Equity is the failure mode.** A template screener that swaps lab
  thresholds for disease flags shuts out most gold-eligible patients
  (hold-out CKD FNR 0.82). Precise screening recovers gold.
- **Hold-out stays frozen.** This demo uses development patients
  (`SYN-00001`–`SYN-03000`) only. The 500-patient gold set has not been
  scored with the LLM. Synthetic data. Not for clinical use.
            """
        )


def _render_patient_card(row: pd.Series, protocol_id: str) -> None:
    gold_eligible, gold_reason = gold_for_row(row, protocol_id)
    with st.container(border=True):
        st.caption("Synthetic patient · development split")
        st.subheader(str(row["patient_id"]))
        meta = st.columns(4)
        meta[0].metric("Age", int(row["age"]))
        meta[1].metric("Sex", str(row["sex"]))
        meta[2].metric("eGFR", f"{float(row['egfr']):.1f}")
        meta[3].metric("HbA1c", f"{float(row['hba1c']):.1f}")
        labs = st.columns(3)
        labs[0].metric("BMI", f"{float(row['bmi']):.1f}")
        labs[1].metric("Race/ethnicity", str(row["race_ethnicity"]))
        labs[2].metric(
            "Dev. gold",
            "Eligible" if gold_eligible else "Ineligible",
        )
        chips = [
            f'<span class="flag-chip">{label}</span>'
            for field, label in CONDITION_LABELS
            if int(row[field]) == 1
        ]
        st.markdown("".join(chips) if chips else "_No condition flags._", unsafe_allow_html=True)
        if not gold_eligible:
            st.caption(f"Gold reason: `{gold_reason}`")
        else:
            st.caption("Gold reason: eligible (independent rules, not the extractor).")


def _render_result_card(
    title: str,
    result: ScreeningResult,
    criteria: EligibilityCriteria,
    gold_eligible: bool,
) -> None:
    badge_cls = "badge-eligible" if result.eligible else "badge-ineligible"
    badge_text = "Eligible" if result.eligible else "Ineligible"
    agrees = result.eligible == gold_eligible
    pill_cls = "agree-pill" if agrees else "differ-pill"
    pill_text = "agrees with development gold" if agrees else "differs from development gold"

    with st.container(border=True):
        st.caption(title)
        st.markdown(
            f'<span class="{badge_cls}">{badge_text}</span>'
            f'<span class="{pill_cls}">{pill_text}</span>',
            unsafe_allow_html=True,
        )
        nums = st.columns(3)
        nums[0].metric("Confidence", f"{result.confidence:.2f}")
        nums[1].metric("P(eligible)", f"{result.p_eligible:.2f}")
        nums[2].metric("Failed criteria", len(result.failed_criteria))

        failed = [ev for ev in result.evaluations if not ev.passed]
        if failed:
            st.markdown("**Why ineligible**")
            for ev in failed:
                st.markdown(f"- `{ev.criterion_id}` ({ev.kind}): {ev.citation}")
        else:
            st.markdown("**All inclusion criteria met; no exclusions triggered.**")

        flags = [flag for flag in criteria.risk_flags if flag]
        st.markdown("**Risk flags**")
        if flags:
            st.markdown(
                "".join(f'<span class="flag-chip">{flag}</span>' for flag in flags),
                unsafe_allow_html=True,
            )
        else:
            st.caption("None extracted.")

        with st.expander("Key citations", expanded=False):
            seen: set[str] = set()
            for citation in result.citations:
                if citation in seen:
                    continue
                seen.add(citation)
                st.markdown(f"> {citation}")
            if not seen:
                st.caption("No citations returned.")

        with st.expander("Why this decision"):
            for line in result.reasoning:
                st.write(line)

        with st.expander("Criterion evaluations"):
            rows = [
                {
                    "id": ev.criterion_id,
                    "kind": ev.kind,
                    "passed": ev.passed,
                    "detail": ev.detail,
                    "citation": ev.citation,
                }
                for ev in result.evaluations
            ]
            st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)


def _render_llm_error(protocol_id: str, exc: Exception) -> None:
    with st.container(border=True):
        st.caption("LLM extractor")
        if isinstance(exc, MissingAPIKeyError):
            st.warning(
                "LLM extraction needs `ANTHROPIC_API_KEY` in a local `.env` "
                "(see `.env.example`). Rule-based screening still works offline."
            )
        else:
            st.error("LLM extraction failed. Rule-based screening is unchanged.")
            st.caption(str(exc))
        st.caption("The hold-out gold set was not scored.")
        if st.button("Retry LLM extract", key=f"retry_llm_{protocol_id}"):
            _clear_llm_cache(protocol_id)
            st.rerun()


def _render_development_panel() -> None:
    with st.container(border=True):
        st.subheader("Development results")
        st.caption(
            "LLM extractor vs gold on a **development** sample only "
            "(n = 100, seed 42, one extract per protocol). "
            "**Not hold-out scores.** The frozen 500-patient LLM score "
            "is a separate one-shot evaluation in README section 5."
        )
        table = pd.DataFrame(DEV_TUNING).rename(
            columns={
                "tp_tn_fp_fn": "TP / TN / FP / FN",
                "gold_eligible": "gold eligible",
            }
        )
        table["accuracy"] = table["accuracy"].map(lambda value: f"{float(value):.3f}")
        table["fnr"] = table["fnr"].map(lambda value: f"{float(value):.1f}")
        st.table(table)
        st.caption(
            "Heart-failure gold-eligible n = 5 on this slice, so the HF FNR "
            "interval is still wide. Do not cite these as the hold-out result."
        )


def _render_figures(protocol_id: str) -> None:
    st.subheader("Hold-out evaluation figures")
    st.caption(
        "Committed **rule-based** precise vs template plots on the frozen "
        "500-patient hold-out. These are not LLM scores. This demo does not "
        "re-run or modify that evaluation."
    )
    row1 = st.columns(2)
    with row1[0]:
        st.markdown("**Template FNR by race/ethnicity**")
        st.image(str(FIGURES_DIR / f"fnr_race_{protocol_id}_template.png"), use_container_width=True)
    with row1[1]:
        st.markdown("**Precise FNR by race/ethnicity**")
        st.image(str(FIGURES_DIR / f"fnr_race_{protocol_id}_precise.png"), use_container_width=True)
    row2 = st.columns(2)
    with row2[0]:
        st.markdown("**Template reliability**")
        st.image(
            str(FIGURES_DIR / f"reliability_{protocol_id}_template.png"),
            use_container_width=True,
        )
    with row2[1]:
        st.markdown("**Precise reliability**")
        st.image(
            str(FIGURES_DIR / f"reliability_{protocol_id}_precise.png"),
            use_container_width=True,
        )
    with st.expander("Age-band FNR (hold-out, rule-based)"):
        age_cols = st.columns(2)
        with age_cols[0]:
            st.caption("Template")
            st.image(
                str(FIGURES_DIR / f"fnr_age_{protocol_id}_template.png"),
                use_container_width=True,
            )
        with age_cols[1]:
            st.caption("Precise")
            st.image(
                str(FIGURES_DIR / f"fnr_age_{protocol_id}_precise.png"),
                use_container_width=True,
            )


@st.cache_data(show_spinner="Loading development cohort…")
def _cached_demo_cohort() -> pd.DataFrame:
    return load_demo_cohort()


def main() -> None:
    st.set_page_config(
        page_title="ProtoScreen",
        page_icon="🩺",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    load_env()
    st.markdown(_CSS, unsafe_allow_html=True)
    _render_disclaimer()
    st.title("ProtoScreen")
    st.caption(
        "Protocol risk and eligibility screener · development patients · "
        "same extract + screen tools as the MCP server"
    )
    _render_about()

    patients = _cached_demo_cohort()
    labels = dict(zip(patients["patient_id"].astype(str), patients["label"].astype(str)))

    with st.sidebar:
        st.header("Screen")
        protocol_id = st.selectbox(
            "Protocol",
            options=list(PROTOCOL_OPTIONS),
            format_func=lambda pid: f"{PROTOCOL_OPTIONS[pid]} ({pid})",
        )
        extractor_choice = st.radio(
            "Extractor",
            options=("rule_based", "llm", "compare"),
            format_func={
                "rule_based": "Rule-based",
                "llm": "LLM",
                "compare": "Compare rule-based vs LLM",
            }.get,
            index=0,
        )
        mode = st.radio(
            "Screening mode",
            options=("precise", "template"),
            help="Template substitutes disease flags for lab thresholds (the FDA template failure mode).",
            index=0,
        )
        query = st.text_input(
            "Search patient ID",
            placeholder="SYN-00007",
            key="patient_id_search",
        )
        ids = filter_development_patient_ids(
            list(patients["patient_id"].astype(str)),
            query,
        )
        if not ids:
            st.warning("No development patients match that search.")
            st.stop()
        gold_col = GOLD_ELIGIBLE_COLUMN[protocol_id]
        preferred = patients.loc[patients[gold_col] == 1, "patient_id"].astype(str)
        default_id = str(preferred.iloc[0]) if len(preferred) else ids[0]
        default_index = ids.index(default_id) if default_id in ids else 0
        patient_id = st.selectbox(
            "Patient",
            options=ids,
            index=default_index,
            format_func=lambda pid: labels.get(pid, pid),
            key="patient_id_select",
        )
        st.caption("Development IDs only (`SYN-00001`–`SYN-03000`). Hold-out is not in this list.")
        with st.expander("Protocol text"):
            st.text(load_protocol_text(protocol_id))

    row = patients.loc[patients["patient_id"] == patient_id].iloc[0]
    patient = row_to_patient(row)
    gold_eligible, _gold_reason = gold_for_row(row, protocol_id)
    mode_label = "precise" if mode == "precise" else "template"

    st.markdown("### Screening result")
    if extractor_choice == "compare":
        rule_result, rule_criteria = screen_with_extractor(
            patient, protocol_id, "rule_based", mode=mode
        )
        llm_criteria, llm_error = _try_llm_criteria(protocol_id)
        _render_patient_card(row, protocol_id)
        rcol, lcol = st.columns(2)
        with rcol:
            _render_result_card(
                f"Rule-based · {mode_label}",
                rule_result,
                rule_criteria,
                gold_eligible,
            )
        with lcol:
            if llm_error is not None or llm_criteria is None:
                _render_llm_error(protocol_id, llm_error or RuntimeError("LLM criteria missing"))
            else:
                llm_result, llm_criteria = screen_with_extractor(
                    patient,
                    protocol_id,
                    "llm",
                    mode=mode,
                    criteria=llm_criteria,
                )
                _render_result_card(
                    f"LLM · {mode_label}",
                    llm_result,
                    llm_criteria,
                    gold_eligible,
                )
        if llm_error is None and llm_criteria is not None:
            if llm_result.eligible == rule_result.eligible:
                st.success("Rule-based and LLM decisions match on this patient.")
            else:
                st.warning("Rule-based and LLM decisions differ on this patient.")
    else:
        left, right = st.columns((0.95, 1.35))
        with left:
            _render_patient_card(row, protocol_id)
        with right:
            if extractor_choice == "llm":
                llm_criteria, llm_error = _try_llm_criteria(protocol_id)
                if llm_error is not None or llm_criteria is None:
                    _render_llm_error(
                        protocol_id, llm_error or RuntimeError("LLM criteria missing")
                    )
                else:
                    result, criteria = screen_with_extractor(
                        patient, protocol_id, "llm", mode=mode, criteria=llm_criteria
                    )
                    _render_result_card("LLM extractor", result, criteria, gold_eligible)
            else:
                result, criteria = screen_with_extractor(
                    patient, protocol_id, "rule_based", mode=mode
                )
                _render_result_card("Rule-based extractor", result, criteria, gold_eligible)

    st.divider()
    _render_development_panel()
    st.divider()
    _render_figures(protocol_id)


if __name__ == "__main__":
    main()
