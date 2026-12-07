import copy

from pharmachain_guard.chain import chain_head, chain_ok, kd, rechain, sha

GENESIS = "0" * 64


def make_records(n=20):
    records = []
    previous = GENESIS
    for i in range(n):
        body = {"i": i, "pred": round(0.5 * i, 5), "lo": 0.0, "hi": 1.0, "p_late": 0.1, "input": sha(str(i).encode()), "model": "m", "kappa": "k"}
        digest = sha((previous + __import__("json").dumps(body, sort_keys=True)).encode())
        records.append({"body": body, "hash": digest})
        previous = digest
    return records


def test_clean_chain_verifies():
    records = make_records()
    assert chain_ok(records)
    assert chain_head(records) == records[-1]["hash"]


def test_edit_without_rechaining_is_detected():
    records = make_records()
    records[7]["body"]["pred"] += 5
    assert not chain_ok(records)


def test_edit_with_rechaining_changes_head():
    records = make_records()
    head = chain_head(records)
    tampered = copy.deepcopy(records)
    tampered[7]["body"]["pred"] += 5
    rechain(tampered)
    assert chain_ok(tampered)
    assert chain_head(tampered) != head


def test_truncation_is_invisible_to_chain_but_changes_head():
    records = make_records()
    head = chain_head(records)
    truncated = records[:15]
    assert chain_ok(truncated)
    assert chain_head(truncated) != head


def test_calibration_digest_is_order_independent():
    assert kd({"a": 1, "b": 2}) == kd({"b": 2, "a": 1})
    assert kd({"a": 1}) != kd({"a": 2})
