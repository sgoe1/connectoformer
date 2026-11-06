import json
from pathlib import Path

from scripts.summarize_neurips_localization import build_audit


def _run(name, state, epoch, metric=None):
    summary = {"epoch": epoch}
    if metric is not None:
        summary.update({
            "eval/syn_node/syn_node_pre_auroc": metric,
            "eval/syn_node/syn_node_post_auroc": metric - 0.1,
            "eval/syn_node/syn_node_pre_p10": 0.05,
            "eval/syn_node/syn_node_post_p10": 0.02,
        })
    return {
        "info": {"name": name, "state": state, "id": f"{name}-{epoch}"},
        "config": {"random_seed": 42, "cross_attn_score_k": 256},
        "summary": summary,
    }


def test_audit_prefers_finished_attempt_and_does_not_fill_missing(tmp_path: Path):
    v1 = tmp_path / "experimental_v1.json"
    v2 = tmp_path / "experimental_v2_postloc.json"
    v1.write_text(json.dumps([
        _run("loc_asym_post512", "crashed", 900, 0.9),
        _run("loc_asym_post512", "finished", 800, 0.7),
        _run("loc_hier32_post512", "finished", 1000),
    ]))
    v2.write_text(json.dumps([
        _run("tokens_only_no_yoo_seed42", "crashed", 100, 0.6),
    ]))

    audit = build_audit([v1, v2])
    rows = {row["name"]: row for row in audit["rows"]}

    assert rows["loc_asym_post512"]["state"] == "finished"
    assert rows["loc_asym_post512"]["metrics"]["pre_auroc"] == 0.7
    assert rows["loc_hier32_post512"]["metrics"]["pre_auroc"] is None
    assert audit["seeded_confirmation"]["complete"] is False
