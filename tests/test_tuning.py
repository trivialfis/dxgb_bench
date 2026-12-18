from collections import Counter
from dataclasses import replace
from functools import partial
from pathlib import Path
from threading import Barrier, get_ident

import pytest

from dxgb_bench.filesystem import file_lock
from dxgb_bench.tuning import (
    ExperimentPlan,
    Score,
    StudyJob,
    Trial,
    compare_studies,
    load_results,
    load_selection,
    run_studies,
)


def test_plan(tmp_path: Path) -> None:
    plan = ExperimentPlan.latin_hypercube(
        {"depth": lambda u: 4 + int(3 * u), "weight": lambda u: 10**u}
    )
    assert Counter(row["depth"] for row in plan.configurations) == {4: 10, 5: 10, 6: 10}
    plan.save(tmp_path / "plan.json")
    assert ExperimentPlan.load(tmp_path / "plan.json") == plan


def test_paired_runs(tmp_path: Path) -> None:
    plan = ExperimentPlan(({"x": 0}, {"x": 1}))
    both = Barrier(2, timeout=10)
    fits = []

    def validate(t: Trial, owner: int) -> Score:
        assert owner == get_ident()
        if t.method == "base":
            both.wait()
        return Score(1.0 if t.params["x"] == int(t.method == "new") else 2.0, 5, 15)

    def refit(t: Trial, data: None, rounds: int) -> float:
        fits.append((t.method, t.config_id, rounds))
        return 4.0 if t.method == "base" else t.config_id + 1.0

    job = StudyJob(
        dataset="toy",
        seed=42,
        data_hash="data",
        split_hash="folds",
        prepare=lambda: None,
        make_cache=lambda _: get_ident(),
        validate=validate,
        refit=refit,
    )
    together, later = tmp_path / "together", tmp_path / "later"
    run = partial(run_studies, plan=plan, protocol={"rounds": 30})
    run([job], methods=["base", "new"], baseline="base", output_dir=together, workers=2)
    assert sorted(fits) == [("base", 0, 5), ("new", 0, 5), ("new", 1, 5)]
    fits.clear()
    run(
        [job],
        methods=["new"],
        baseline="base",
        baseline_dir=together,
        output_dir=later,
        workers=1,
    )
    assert fits == [("new", 1, 5), ("new", 0, 5)]
    assert load_selection(together) == (["base", "new"], "base", None)
    assert load_selection(later) == (["new"], "base", together.resolve())
    base = together / "results/base"
    assert compare_studies(base, later / "results/new") == compare_studies(
        base, together / "results/new"
    )
    assert compare_studies(base, later / "results/new")["overall"] == pytest.approx(
        {"paired_cv": 1.0, "tuned_test": 0.5, "drop_in_test": 0.25}
    )
    with pytest.raises(ValueError, match="Incompatible"):
        run(
            [replace(job, split_hash="different")],
            methods=["third"],
            output_dir=later,
            resume=True,
        )
    assert load_selection(later) == (["new"], "base", together.resolve())
    # Both sides lack the same job. A partial suite must not look complete.
    for directory in (base, later / "results/new"):
        (directory / "toy.42.json").unlink()
    with pytest.raises(ValueError, match="Incomplete"):
        compare_studies(base, later / "results/new")


def test_resume(tmp_path: Path) -> None:
    seen = []

    def validate(t: Trial, cache: None) -> Score:
        seen.append(t.config_id)
        if len(seen) == 2:
            raise RuntimeError("failed fit")
        return Score(0.1, 2, 12)

    refits = []

    def refit(t: Trial, data: None, rounds: int) -> float:
        refits.append(t.config_id)
        if len(refits) == 1:
            raise RuntimeError("failed refit")
        return 0.2

    job = StudyJob(
        dataset="toy",
        seed=7,
        data_hash="data",
        split_hash="folds",
        prepare=lambda: None,
        make_cache=lambda _: None,
        validate=validate,
        refit=refit,
    )
    plan = ExperimentPlan(({}, {}, {}))
    out = tmp_path / "run"
    run = partial(
        run_studies,
        [job],
        methods=["a"],
        plan=plan,
        output_dir=out,
        protocol={"rounds": 30},
    )
    with pytest.raises(RuntimeError, match="failed fit"):
        run(workers=1)
    assert load_selection(out) == (["a"], None, None)
    with file_lock(out / ".lock"), pytest.raises(BlockingIOError):
        run(workers=2, resume=True)
    with pytest.raises(RuntimeError, match="failed refit"):
        run(workers=2, resume=True)
    run(resume=True)
    run(resume=True)
    assert refits == [0, 0]
    assert seen[:2] == [0, 1] and sorted(seen[2:]) == [1, 2]
    result = load_results(out / "results/a")["toy", 7]
    assert result["best_config_id"] == 0 and result["test_loss"] == 0.2
