"""
Tests for the production-model tie-break rule.

Why it exists: selecting the best model per head maximises two numbers and is
blind to everything else about serving. It once chose a two-model composite
whose department model led by 0.0002 macro-F1 - inside the measured bootstrap
interval - at the cost of a second checkpoint, a second forward pass, two
disagreeing attention maps in the UI, and a higher false-review rate on short
complaints. The rule prefers one model when it is tied with both winners.
"""

import pytest

torch = pytest.importorskip("torch")

from nlp.training.select_production_model import find_tied_single_model

TOL = 0.005


def run(name, dept, urgency=None):
    return {"run_name": name, "val_dept_macro_f1": dept, "val_urgency_macro_f1": urgency,
            "model_type": "gru", "multi_task": urgency is not None, "optimizer": "adam"}


def test_a_tied_single_model_is_preferred_over_a_composite():
    """The real case: 0.8164/0.8934 against winners of 0.8166 and 0.8946."""
    candidates = [
        run("gru_rmsprop", 0.8166),                       # best department, no urgency head
        run("gru_multitask_focal", 0.8042, 0.8946),       # best urgency
        run("gru_multitask_rmsprop_big", 0.8164, 0.8934),  # tied with both
    ]
    chosen = find_tied_single_model(candidates, candidates[0], candidates[1], TOL)
    assert chosen is not None
    assert chosen["run_name"] == "gru_multitask_rmsprop_big"


def test_no_tie_break_when_the_gap_is_real():
    """A model clearly behind on a head must not be promoted."""
    candidates = [
        run("best_dept", 0.8500),
        run("best_urgency", 0.8000, 0.9000),
        run("middling", 0.8300, 0.8600),  # 0.02 behind on both
    ]
    assert find_tied_single_model(candidates, candidates[0], candidates[1], TOL) is None


def test_tie_on_one_head_only_is_not_enough():
    candidates = [
        run("best_dept", 0.8500),
        run("best_urgency", 0.8000, 0.9000),
        run("close_on_dept_only", 0.8480, 0.8000),
    ]
    assert find_tied_single_model(candidates, candidates[0], candidates[1], TOL) is None


def test_department_only_models_are_never_chosen():
    """A model with no urgency head cannot serve both heads."""
    candidates = [
        run("best_dept", 0.8500),               # no urgency head
        run("best_urgency", 0.8499, 0.9000),
    ]
    chosen = find_tied_single_model(candidates, candidates[0], candidates[1], TOL)
    assert chosen is not None
    assert chosen["run_name"] == "best_urgency"


def test_the_best_combined_score_wins_among_tied_candidates():
    """Deterministic: several models can tie, the strongest pair of scores wins."""
    candidates = [
        run("best_dept", 0.8500),
        run("best_urgency", 0.8460, 0.9000),   # combined 1.7460
        run("tied_a", 0.8470, 0.8970),         # combined 1.7440
        run("tied_b", 0.8490, 0.8980),         # combined 1.7470 - highest
    ]
    chosen = find_tied_single_model(candidates, candidates[0], candidates[1], TOL)
    assert chosen["run_name"] == "tied_b"


def test_exact_tolerance_boundary_counts_as_tied():
    candidates = [
        run("best_dept", 0.8500),
        run("best_urgency", 0.8000, 0.9000),
        run("boundary", 0.8500 - TOL, 0.9000 - TOL),
    ]
    chosen = find_tied_single_model(candidates, candidates[0], candidates[1], TOL)
    assert chosen["run_name"] == "boundary"


def test_interrupted_runs_are_not_selectable(tmp_path, monkeypatch, capsys):
    """
    A checkpoint with no training log came from a run that did not finish. It is
    a real file holding the best epoch so far, but it is not a comparable
    result, so it must never be servable. Not hypothetical: a cancelled
    experiment left exactly this behind.
    """
    import csv as csv_module

    from nlp.training import select_production_model as sel

    monkeypatch.setattr(sel, "SAVED_MODELS_DIR", str(tmp_path))

    def save(run_name, dept_f1, with_log=True):
        torch.save({"model_type": "gru", "multi_task": True, "val_dept_macro_f1": dept_f1,
                    "model_cfg": {"optimizer": "adam"}, "state_dict": {}},
                   tmp_path / f"{run_name}_best.pt")
        if with_log:
            with open(tmp_path / f"{run_name}_training_log.csv", "w", newline="", encoding="utf-8") as f:
                writer = csv_module.DictWriter(f, fieldnames=["epoch", "val_dept_macro_f1",
                                                              "val_urgency_macro_f1"])
                writer.writeheader()
                writer.writerow({"epoch": 1, "val_dept_macro_f1": dept_f1,
                                 "val_urgency_macro_f1": 0.80})

    save("finished_run", 0.8100)
    save("interrupted_run", 0.9900, with_log=False)   # would win if it counted

    names = [c["run_name"] for c in sel.collect_candidates()]
    assert names == ["finished_run"]
    assert "interrupted_run" in capsys.readouterr().out


def test_search_trial_checkpoints_are_not_selectable(tmp_path, monkeypatch):
    """Search trials train at a reduced epoch budget; they must not be served."""
    import csv as csv_module

    from nlp.training import select_production_model as sel

    monkeypatch.setattr(sel, "SAVED_MODELS_DIR", str(tmp_path))

    for run_name, dept_f1 in [("real_run", 0.8100), ("gru_multitask_hpsearch", 0.9900),
                              ("gru_multitask_smoketest", 0.9800)]:
        torch.save({"model_type": "gru", "multi_task": True, "val_dept_macro_f1": dept_f1,
                    "model_cfg": {"optimizer": "adam"}, "state_dict": {}},
                   tmp_path / f"{run_name}_best.pt")
        with open(tmp_path / f"{run_name}_training_log.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv_module.DictWriter(f, fieldnames=["epoch", "val_dept_macro_f1",
                                                          "val_urgency_macro_f1"])
            writer.writeheader()
            writer.writerow({"epoch": 1, "val_dept_macro_f1": dept_f1, "val_urgency_macro_f1": 0.80})

    assert [c["run_name"] for c in sel.collect_candidates()] == ["real_run"]


def test_zero_tolerance_disables_the_rule_unless_scores_match_exactly():
    candidates = [
        run("best_dept", 0.8500),
        run("best_urgency", 0.8000, 0.9000),
        run("near", 0.8499, 0.8999),
    ]
    assert find_tied_single_model(candidates, candidates[0], candidates[1], 0.0) is None
