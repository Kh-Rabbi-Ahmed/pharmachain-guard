import json

import torch

from . import state
from .audit import Scorer, replay
from .chain import chain_ok
from .neural import Net


def verify(artifact_dir, output):
    with open(f"{artifact_dir}/record_full_seed0.json") as handle:
        record = json.load(handle)
    with open(f"{artifact_dir}/full_seed0_norm.json") as handle:
        norm = json.load(handle)
    ctx = state.BASE
    model = Net(ctx, 1, 1, 1, ctx.FEAT["s"].shape[1])
    model.load_state_dict(torch.load(f"{artifact_dir}/full_seed0.pt"))
    model.eval()
    model.mu, model.sd = norm["mu"], norm["sd"]
    scorer = Scorer(ctx, "nn", model)
    scores = scorer.predict(ctx.te)
    difference = max(abs(a - b) for a, b in zip(scores, record["pred_exact"]))
    flagged = replay(ctx, record["records"], scorer, ctx.te, record["kappa"])
    result = {
        "environment_recorded": record["env"],
        "environment_verifier": state.HW,
        "chain_ok": chain_ok(record["records"]),
        "head_matches": record["records"][-1]["hash"] == record["head"],
        "max_abs_score_diff_days": float(difference),
        "tolerance_days": 1e-3,
        "records_flagged_by_replay": len(flagged),
    }
    with open(output, "w") as handle:
        json.dump(result, handle, indent=1)
    print(json.dumps(result, indent=1))
    return result
