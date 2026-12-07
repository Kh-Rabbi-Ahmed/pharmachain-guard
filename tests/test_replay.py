import copy

import numpy as np
import pytest

pytest.importorskip("torch")

from pharmachain_guard.audit import Scorer, calib_state, commit, replay
from pharmachain_guard.chain import chain_head, chain_ok, rechain


class LinearModel:
    def __init__(self, weights, shift=0.0):
        self.weights = weights
        self.shift = shift

    def predict(self, X):
        return X @ self.weights + self.shift

    def stub_digest(self):
        return (self.weights.round(8).tobytes(), self.shift)


@pytest.fixture(scope="module")
def audit_setup(base):
    X = base.FEAT["h"]
    rng = np.random.default_rng(0)
    weights = rng.normal(scale=0.1, size=X.shape[1])
    scorer = Scorer(base, "xgb", LinearModel(weights), "h")
    validation_pred = scorer.predict(base.va)
    kappa = calib_state(base, validation_pred)
    records, head = commit(base, scorer, base.te, kappa)
    return scorer, kappa, records, head


def test_clean_replay_flags_nothing(base, audit_setup):
    scorer, kappa, records, head = audit_setup
    assert chain_ok(records)
    assert replay(base, records, scorer, base.te, kappa) == []


def test_forged_score_with_recomputed_chain_is_caught_by_replay(base, audit_setup):
    scorer, kappa, records, head = audit_setup
    forged = copy.deepcopy(records)
    forged[3]["body"]["pred"] += 5
    rechain(forged)
    assert chain_ok(forged)
    assert chain_head(forged) != head
    assert 3 in replay(base, forged, scorer, base.te, kappa)


def test_altered_model_is_caught(base, audit_setup):
    scorer, kappa, records, head = audit_setup
    altered = Scorer(base, "xgb", LinearModel(scorer.model.weights, shift=3.0), "h")
    flagged = replay(base, records, altered, base.te, kappa)
    assert len(flagged) == len(records)


def test_altered_calibration_state_is_caught(base, audit_setup):
    scorer, kappa, records, head = audit_setup
    flagged = replay(base, records, scorer, base.te, dict(kappa, q=kappa["q"] * 0.5))
    assert len(flagged) == len(records)


def test_truncation_is_detected_only_by_anchored_head(audit_setup):
    scorer, kappa, records, head = audit_setup
    truncated = records[: int(len(records) * 0.9)]
    assert chain_ok(truncated)
    assert chain_head(truncated) != head
