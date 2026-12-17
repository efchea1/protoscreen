from agent.cli import route


def test_screen_route_mentions_patient(monkeypatch) -> None:
    from mcp_server.schemas import PatientProfile
    from mcp_server.tools import extract_protocol, screen_one

    patient = PatientProfile(
        patient_id="SYN-03001",
        age=60,
        sex="Male",
        race_ethnicity="White",
        bmi=27.0,
        obesity=0,
        diabetes=0,
        hypertension=1,
        ckd=0,
        prior_mi=0,
        heart_failure=1,
        copd=0,
        prior_stroke=0,
        egfr=60.0,
        hba1c=5.5,
    )

    def fake_load(_pid: str) -> PatientProfile:
        return patient

    monkeypatch.setattr("agent.cli._load_patient", fake_load)
    payload = route("Please screen SYN-03001 on the heart failure protocol")
    assert payload["tool"] == "screen_patient"
    assert payload["extractor"] == "rule_based"
    expected = screen_one(patient, extract_protocol("hf-sglt2")).eligible
    assert payload["result"]["eligible"] is expected
