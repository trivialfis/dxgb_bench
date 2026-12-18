"""Paired method comparisons on a fixed, reusable hyperparameter plan."""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import threading
from collections import defaultdict, deque
from collections.abc import Callable, Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from statistics import geometric_mean
from types import MappingProxyType
from typing import Any, Generic, TypeVar

from scipy.stats import qmc

from .filesystem import file_lock, write_json

_LOG = logging.getLogger(__name__)
Data = TypeVar("Data")
Cache = TypeVar("Cache")
Value = float | int | str | bool | None
Params = Mapping[str, Value]
Record = dict[str, Any]


@dataclass(frozen=True)
class ExperimentPlan:
    """Ordered parameter rows. A row's index is its permanent configuration ID."""

    configurations: tuple[Params, ...]
    seed: int = 42

    def __post_init__(self) -> None:
        if not self.configurations:
            raise ValueError("Empty experiment plan")
        rows = tuple(MappingProxyType(dict(row)) for row in self.configurations)
        object.__setattr__(self, "configurations", rows)
        json.dumps(self.to_dict(), allow_nan=False)

    @classmethod
    def latin_hypercube(
        cls,
        distributions: Mapping[str, Callable[[float], Value]],
        *,
        n_trials: int = 30,
        seed: int = 42,
    ) -> ExperimentPlan:
        """Map one stratified coordinate in [0, 1) per parameter through its quantile function."""
        if n_trials < 1 or not distributions:
            raise ValueError("Expected positive n_trials and at least one parameter")
        names = sorted(distributions)
        points = qmc.LatinHypercube(d=len(names), seed=seed).random(n_trials)
        rows = tuple(
            {
                key: distributions[key](float(u))
                for key, u in zip(names, point, strict=True)
            }
            for point in points
        )
        return cls(rows, seed)

    def to_dict(self) -> Record:
        return {
            "seed": self.seed,
            "configurations": [dict(row) for row in self.configurations],
        }

    def save(self, path: Path) -> None:
        write_json(path, self.to_dict())

    @classmethod
    def load(cls, path: Path) -> ExperimentPlan:
        saved = json.loads(path.read_text())
        return cls(tuple(saved["configurations"]), saved["seed"])


@dataclass(frozen=True)
class Trial:
    method: str
    seed: int
    config_id: int
    params: Params


@dataclass(frozen=True)
class Score:
    """Validation loss and one-based round counts for one configuration."""

    loss: float
    rounds: int
    trained_rounds: int


@dataclass(frozen=True, kw_only=True)
class StudyJob(Generic[Data, Cache]):
    """One dataset and training seed, shared across all requested methods.

    prepare loads read-only data once. make_cache builds worker-private folds.
    validate uses only the training portion. refit trains on that full portion
    for the selected number of rounds and returns the held-out loss.
    """

    dataset: str
    seed: int
    data_hash: str
    split_hash: str
    prepare: Callable[[], Data]
    make_cache: Callable[[Data], Cache]
    validate: Callable[[Trial, Cache], Score]
    refit: Callable[[Trial, Data, int], float]


def _check_name(name: str) -> None:
    if not name or name in (".", "..") or Path(name).name != name:
        raise ValueError(f"Invalid name: {name!r}")


def load_run(directory: Path) -> tuple[ExperimentPlan, Record]:
    """Read the shared plan and structured experiment settings."""
    plan = ExperimentPlan.load(directory / "plan.json")
    manifest = json.loads((directory / "manifest.json").read_text())
    if not isinstance(manifest["jobs"], list):
        raise ValueError("Incompatible checkpoint format. Start a new run.")
    return plan, manifest


def load_selection(directory: Path) -> tuple[list[str], str | None, Path | None]:
    """Return the methods and baseline from the last accepted invocation."""
    path = directory / "selection.json"
    try:
        saved = json.loads(path.read_text())
        methods = saved["methods"]
        baseline = saved["baseline"]
        prior = saved["baseline_dir"]
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise ValueError(f"Cannot restore methods and baseline from {path}") from error
    if (
        not isinstance(methods, list)
        or not methods
        or not all(isinstance(m, str) and m for m in methods)
        or len(set(methods)) != len(methods)
        or (baseline is not None and (not isinstance(baseline, str) or not baseline))
        or (
            prior is not None
            and (
                not isinstance(prior, str)
                or not Path(prior).is_absolute()
                or baseline is None
                or baseline in methods
            )
        )
    ):
        raise ValueError(f"Invalid methods or baseline in {path}")
    return methods, baseline, Path(prior) if prior is not None else None


def _run_id(plan: ExperimentPlan, manifest: Record) -> str:
    # Bind each checkpoint to the plan and protocol without repeating either.
    text = json.dumps([plan.to_dict(), manifest], sort_keys=True, allow_nan=False)
    return hashlib.sha256(text.encode()).hexdigest()


def _read(path: Path, run_id: str, size: int) -> Record:
    saved: Record = json.loads(path.read_text())
    if (
        saved["method"] != path.parent.name
        or saved["run_id"] != run_id
        or path.name != f"{saved['dataset']}.{saved['seed']}.json"
    ):
        raise ValueError(f"Incompatible checkpoint in {path}")
    trials = saved["trials"]
    if len(trials) != size or any(
        t is not None and t["config_id"] != i for i, t in enumerate(trials)
    ):
        raise ValueError(f"Misaligned configurations in {path}")
    if "best_config_id" in saved and (
        None in trials
        or saved["best_config_id"] != _best(saved)
        or str(saved["best_config_id"]) not in saved["test_losses"]
    ):
        raise ValueError(f"Inconsistent selection in {path}")
    return saved


def _best(record: Record) -> int:
    return int(min(record["trials"], key=lambda t: t["loss"])["config_id"])


@dataclass(eq=False)
class _Study:
    job: StudyJob[Any, Any]
    plan: ExperimentPlan
    records: dict[str, Record]
    paths: dict[str, Path]
    remaining: deque[Trial]
    baseline: str | None
    workers: int = 0
    lock: threading.Lock = field(default_factory=threading.Lock)

    @cached_property
    def data(self) -> Any:
        return self.job.prepare()

    def evaluate(self, trial: Trial, cache: Any) -> None:
        score = self.job.validate(trial, cache)
        if (
            not math.isfinite(score.loss)
            or not 1 <= score.rounds <= score.trained_rounds
        ):
            raise ValueError(f"Invalid validation result for {trial}: {score}")
        with self.lock:
            record = self.records[trial.method]
            record["trials"][trial.config_id] = {
                "config_id": trial.config_id,
                "loss": float(score.loss),
                "rounds": int(score.rounds),
                "trained_rounds": int(score.trained_rounds),
            }
            write_json(self.paths[trial.method], record)
        _LOG.info(
            "%s %s config %d loss %g",
            self.job.dataset,
            trial.method,
            trial.config_id,
            score.loss,
        )

    def refits(self) -> Iterator[tuple[str, int, int]]:
        # Freeze all choices before evaluating any test loss.
        best = {name: _best(record) for name, record in self.records.items()}
        for name in self.paths:
            selected = [best[name]]
            if self.baseline is not None and best[self.baseline] != best[name]:
                selected.append(best[self.baseline])
            for i in selected:
                if str(i) not in self.records[name]["test_losses"]:
                    yield name, i, best[name]

    def finish(self) -> None:
        for name, i, best in self.refits():
            record = self.records[name]
            trial = Trial(name, self.job.seed, i, self.plan.configurations[i])
            loss = self.job.refit(trial, self.data, record["trials"][i]["rounds"])
            if not math.isfinite(loss):
                raise ValueError(f"Invalid test loss for {trial}: {loss}")
            record["test_losses"][str(i)] = float(loss)
            record["best_config_id"] = best
            write_json(self.paths[name], record)


def _schedule(studies: list[_Study], workers: int) -> None:
    lock = threading.Lock()
    stopped = threading.Event()

    def run_trials(state: _Study, trial: Trial) -> None:
        with state.lock:
            data = state.data
        cache = state.job.make_cache(data)
        while True:
            state.evaluate(trial, cache)
            with lock:
                if not state.remaining or stopped.is_set():
                    return
                trial = state.remaining.popleft()

    def worker() -> None:
        while not stopped.is_set():
            with lock:
                if not studies:
                    return
                state = min(studies, key=lambda s: s.workers)
                state.workers += 1
                trial = state.remaining.popleft() if state.remaining else None
                if not state.remaining:
                    studies.remove(state)

            if trial is not None:
                run_trials(state, trial)
            with lock:
                state.workers -= 1
                last = state.workers == 0
            if last and not stopped.is_set():
                state.finish()

    slots = min(workers, sum(max(1, len(s.remaining)) for s in studies))
    with ThreadPoolExecutor(max_workers=slots) as executor:
        try:
            futures = [executor.submit(worker) for _ in range(slots)]
            for future in as_completed(futures):
                future.result()
        finally:
            stopped.set()


def run_studies(
    jobs: Sequence[StudyJob[Any, Any]],
    *,
    plan: ExperimentPlan,
    methods: Sequence[str],
    output_dir: Path,
    protocol: Record | str,
    baseline: str | None = None,
    baseline_dir: Path | None = None,
    threads_per_worker: int = 1,
    workers: int | None = None,
    resume: bool = False,
) -> None:
    """Evaluate one or more methods on the same rows, seeds and configurations.

    Supply shared protocol settings such as the metric and stopping rule.
    Set the learner's own thread count to threads_per_worker. Input order
    breaks scheduling ties, so put large datasets first. A baseline outside
    methods is read from baseline_dir (default output_dir) and never trained.
    """
    if threads_per_worker < 1:
        raise ValueError("threads_per_worker must be positive")
    if workers is None:
        cpus = (
            len(os.sched_getaffinity(0))
            if hasattr(os, "sched_getaffinity")
            else os.cpu_count() or 1
        )
        workers = max(1, cpus // threads_per_worker)
    if workers < 1 or not jobs or not protocol:
        raise ValueError("Expected positive workers, jobs and a protocol fingerprint")
    if not methods or isinstance(methods, str) or len(set(methods)) != len(methods):
        raise ValueError("Expected a sequence of unique methods")
    for name in methods:
        _check_name(name)
    if baseline is not None:
        _check_name(baseline)
    if baseline_dir is not None and (baseline is None or baseline in methods):
        raise ValueError("An external baseline must be named and excluded from methods")
    if len({(j.dataset, j.seed) for j in jobs}) != len(jobs):
        raise ValueError("Duplicate dataset and seed")
    for job in jobs:
        _check_name(job.dataset)
        if not job.data_hash or not job.split_hash:
            raise ValueError("Supply data and split fingerprints")
    manifest = {
        "protocol": protocol,
        "threads_per_worker": threads_per_worker,
        "jobs": [
            {
                "dataset": j.dataset,
                "seed": j.seed,
                "data_hash": j.data_hash,
                "split_hash": j.split_hash,
            }
            for j in sorted(jobs, key=lambda j: (j.dataset, j.seed))
        ],
    }
    run_id = _run_id(plan, manifest)

    def check_run(directory: Path) -> None:
        if _run_id(*load_run(directory)) != run_id:
            raise ValueError(f"Incompatible plan, jobs or protocol in {directory}")

    if baseline_dir is not None:
        check_run(baseline_dir)
    if not resume:
        output_dir.mkdir(parents=True)
    elif not output_dir.is_dir():
        raise ValueError("Cannot resume a missing run")

    with file_lock(output_dir / ".lock", blocking=False):
        if resume:
            check_run(output_dir)
        else:
            plan.save(output_dir / "plan.json")
            write_json(output_dir / "manifest.json", manifest)
        studies = []
        size = len(plan.configurations)
        for job in jobs:
            filename = f"{job.dataset}.{job.seed}.json"
            paths = {m: output_dir / "results" / m / filename for m in methods}
            records = {}
            for m, dest in paths.items():
                if dest.exists():
                    records[m] = _read(dest, run_id, size)
                else:
                    records[m] = {
                        "run_id": run_id,
                        "dataset": job.dataset,
                        "seed": job.seed,
                        "method": m,
                        "trials": [None] * size,
                        "test_losses": {},
                    }
            if baseline is not None and baseline not in methods:
                source = (baseline_dir or output_dir) / "results" / baseline / filename
                records[baseline] = _read(source, run_id, size)
                if "best_config_id" not in records[baseline]:
                    raise ValueError(f"Unfinished baseline in {source}")
            remaining = deque(
                Trial(m, job.seed, i, params)
                for i, params in enumerate(plan.configurations)
                for m in methods
                if records[m]["trials"][i] is None
            )
            study = _Study(job, plan, records, paths, remaining, baseline)
            if remaining or any(study.refits()):
                studies.append(study)
        # Keep the invocation separate from the shared, method-independent plan.
        # Persist it under the run lock before the first fit can be interrupted.
        write_json(
            output_dir / "selection.json",
            {
                "methods": list(methods),
                "baseline": baseline,
                "baseline_dir": str(baseline_dir.resolve()) if baseline_dir else None,
            },
        )
        if studies:
            _schedule(studies, workers)


class IncompleteStudy(ValueError):
    """A method still has missing trials or validation winners to refit."""


def load_results(method: Path) -> dict[tuple[str, int], Record]:
    """Load one complete method by dataset and seed. Include its tuned test loss."""
    plan, manifest = load_run(method.parent.parent)
    run_id = _run_id(plan, manifest)
    expected = {f"{j['dataset']}.{j['seed']}.json" for j in manifest["jobs"]}
    if not expected or {p.name for p in method.glob("*.json")} != expected:
        raise IncompleteStudy(
            f"Incomplete or unexpected dataset/seed pairs in {method}"
        )
    results = {}
    for filename in sorted(expected):
        path = method / filename
        record = _read(path, run_id, len(plan.configurations))
        if "best_config_id" not in record:
            raise IncompleteStudy(f"Incomplete study in {path}")
        record["test_loss"] = record["test_losses"][str(record["best_config_id"])]
        results[record["dataset"], record["seed"]] = record
    return results


def compare_studies(baseline: Path, method: Path) -> Record:
    """Compare two method directories, including across separately scheduled runs.

    Ratios below one favor method. Use equal weights for configurations within
    a seed, seeds within a dataset, and datasets in the overall geometric mean.
    A drop-in ratio requires test evaluation at the baseline's selected ID.
    """
    left, right = load_results(baseline), load_results(method)
    if left.keys() != right.keys():
        raise ValueError("Incompatible dataset/seed pairs")
    ratios: dict[str, list[dict[str, float]]] = defaultdict(list)
    for key, a in left.items():
        b = right[key]
        if a["run_id"] != b["run_id"]:
            raise ValueError("Incompatible plan, jobs or protocol")
        for record in (a, b):
            losses = [t["loss"] for t in record["trials"]] + list(
                record["test_losses"].values()
            )
            if not all(math.isfinite(v) and v > 0 for v in losses):
                raise ValueError(f"Loss ratios require finite positive losses: {key}")
        i = str(a["best_config_id"])
        row = {
            "paired_cv": geometric_mean(
                y["loss"] / x["loss"]
                for x, y in zip(a["trials"], b["trials"], strict=True)
            ),
            "tuned_test": b["test_loss"] / a["test_loss"],
        }
        if i in b["test_losses"]:
            row["drop_in_test"] = b["test_losses"][i] / a["test_loss"]
        ratios[a["dataset"]].append(row)

    def average(rows: list[dict[str, float]]) -> dict[str, float]:
        return {
            key: geometric_mean(r[key] for r in rows)
            for key in rows[0]
            if all(key in r for r in rows)
        }

    datasets = {name: average(rows) for name, rows in ratios.items()}
    return {"datasets": datasets, "overall": average(list(datasets.values()))}
