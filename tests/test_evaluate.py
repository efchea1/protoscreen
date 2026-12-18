from mcp_server.paths import GOLD_CSV
from mcp_server.tools import evaluate_batch


def test_evaluate_batch_precise_is_perfect_on_holdout_slice() -> None:
    report = evaluate_batch(
        protocol_id="ckd-sglt2",
        mode="precise",
        split="holdout",
        max_patients=25,
    )
    assert report["n"] == 25
    assert report["disclaimer"].startswith("ALL PATIENT DATA ARE SYNTHETIC")
    assert report["overall"]["accuracy"] == 1.0
    assert report["overall"]["fnr"] == 0.0


def test_t2d_holdout_eval_does_not_write_gold() -> None:
    before = GOLD_CSV.read_bytes()
    report = evaluate_batch(
        protocol_id="t2d-sglt2",
        mode="precise",
        split="holdout",
        max_patients=25,
    )
    assert report["protocol_id"] == "t2d-sglt2"
    assert report["n"] == 25
    assert report["overall"]["accuracy"] == 1.0
    assert report["overall"]["fnr"] == 0.0
    assert GOLD_CSV.read_bytes() == before
