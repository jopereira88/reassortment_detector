"""Unit tests for progress reporting and the parallel execution helper."""

from __future__ import annotations

import io
import logging
import os

import pytest

from reassortment_detector.parallel import (
    clear_worker_state,
    flatten,
    get_worker_state,
    map_tasks,
    resolve_job_count,
    set_worker_state,
)
from reassortment_detector.progress import (
    ProgressBar,
    format_duration,
    iter_with_progress,
    progress_enabled,
)


def test_progress_bar_renders_stage_counter_and_completion() -> None:
    """Verify the bar reports stage position, counts, and a final duration line."""
    stream = io.StringIO()
    with ProgressBar(
        total=4,
        label="Screening",
        enabled=True,
        stage_position=(3, 7),
        stream=stream,
    ) as bar:
        for index in range(4):
            bar.update(1, detail=f"pair{index}")

    output = stream.getvalue()
    final_line = output.rsplit("\r", 1)[-1]
    assert "[3/7] Screening" in final_line
    assert "4/4 (100.0%)" in final_line
    assert final_line.rstrip().endswith("in 0s")


def test_progress_bar_disabled_logs_instead_of_drawing(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Verify a disabled bar writes nothing to the stream but logs completion."""
    stream = io.StringIO()
    with caplog.at_level(logging.INFO, logger="reassortment_detector.progress"):
        with ProgressBar(
            total=2, label="Loading trees", enabled=False, stream=stream
        ) as bar:
            bar.update(2)

    assert stream.getvalue() == ""
    messages = [record.getMessage() for record in caplog.records]
    assert any("Loading trees' finished: 2 of 2" in message for message in messages)
    # The opening render must not emit a redundant 0% record.
    assert not any("0/2" in message for message in messages)


def test_progress_bar_zero_total_is_inert() -> None:
    """Verify an empty stage draws nothing and does not divide by zero."""
    stream = io.StringIO()
    with ProgressBar(total=0, label="Nothing", enabled=True, stream=stream) as bar:
        bar.update(1)
    assert stream.getvalue() == ""


def test_iter_with_progress_yields_every_item() -> None:
    """Verify the iterator wrapper is transparent to the consumed sequence."""
    items = list(range(5))
    assert list(iter_with_progress(items, label="x", enabled=False)) == items


def test_progress_enabled_respects_explicit_choice_and_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify explicit flags win over detection and the opt-out variable is honored."""
    assert progress_enabled(True) is True
    assert progress_enabled(False) is False

    monkeypatch.setenv("REASSORTMENT_NO_PROGRESS", "1")
    assert progress_enabled(None) is False


def test_format_duration_units() -> None:
    """Verify durations render as seconds, minutes, or hours."""
    assert format_duration(0.4) == "0s"
    assert format_duration(45) == "45s"
    assert format_duration(135) == "2m15s"
    assert format_duration(7260) == "2h01m"


def test_resolve_job_count_modes() -> None:
    """Verify worker-count resolution for explicit, auto, and relative requests."""
    try:
        available = len(os.sched_getaffinity(0))
    except AttributeError:  # pragma: no cover - non-Linux platforms
        available = os.cpu_count() or 1

    assert resolve_job_count(1) == 1
    assert resolve_job_count(3) == 3
    assert resolve_job_count(None) == available
    assert resolve_job_count(0) == available
    assert resolve_job_count(-1) == max(available, 1)
    assert resolve_job_count(-available) >= 1


def _square(value: int) -> int:
    """Square a value, for serial and parallel map tests.

    Parameters
    ----------
    value : int
        Input value.

    Returns
    -------
    int
        ``value`` squared.
    """
    return value * value


def _read_state(key: str) -> int:
    """Return an entry of the inherited worker state.

    Parameters
    ----------
    key : str
        State key.

    Returns
    -------
    int
        Stored value.
    """
    return int(get_worker_state("numbers")[key])


def _boom(value: int) -> int:
    """Raise, to confirm worker exceptions propagate.

    Parameters
    ----------
    value : int
        Unused.

    Returns
    -------
    int
        Never returns.

    Raises
    ------
    RuntimeError
        Always.
    """
    raise RuntimeError("worker failed")


@pytest.mark.parametrize("jobs", [1, 3])
def test_map_tasks_preserves_task_order(jobs: int) -> None:
    """Verify results come back in task order, serially and across processes."""
    tasks = list(range(10))
    assert list(map_tasks(_square, tasks, jobs=jobs, label="sq", progress=False)) == [
        value * value for value in tasks
    ]


def test_map_tasks_shares_inherited_state() -> None:
    """Verify forked workers read state installed before the pool is created."""
    set_worker_state(numbers={"a": 1, "b": 2, "c": 3})
    try:
        results = list(
            map_tasks(_read_state, ["a", "b", "c"], jobs=3, label="state", progress=False)
        )
    finally:
        clear_worker_state()
    assert results == [1, 2, 3]


def test_map_tasks_propagates_worker_exceptions() -> None:
    """Verify an exception inside a worker surfaces to the caller."""
    with pytest.raises(RuntimeError, match="worker failed"):
        list(map_tasks(_boom, [1, 2, 3], jobs=2, label="boom", progress=False))


def test_get_worker_state_missing_key_raises() -> None:
    """Verify a missing state key fails loudly rather than silently."""
    clear_worker_state()
    with pytest.raises(KeyError, match="absent_key"):
        get_worker_state("absent_key")


def test_flatten_concatenates_in_order() -> None:
    """Verify per-task result lists are concatenated in input order."""
    assert flatten([[1, 2], [], [3], [4, 5]]) == [1, 2, 3, 4, 5]
