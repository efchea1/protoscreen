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
