"""Process-level parallelism helpers with progress reporting.

Worker processes are created with the ``fork`` start method where available so
that large read-only inputs (patristic distance matrices, encoded bootstrap
forests) are shared copy-on-write instead of being pickled. Tasks therefore
communicate through module-level state installed by :func:`set_worker_state`
before the pool is created, and return only small result objects.
"""

from __future__ import annotations

import logging
import multiprocessing as mp
import os
from collections.abc import Callable, Iterable, Iterator, Sequence
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from typing import Any, TypeVar

from reassortment_detector.progress import ProgressBar

LOGGER = logging.getLogger("reassortment_detector.parallel")

T = TypeVar("T")
R = TypeVar("R")

_WORKER_STATE: dict[str, Any] = {}

# How long to block waiting for a worker before refreshing the progress display.
_HEARTBEAT_SECONDS = 5.0


def resolve_job_count(jobs: int | None) -> int:
    """Resolve the requested worker count into a concrete number of processes.

    Parameters
    ----------
    jobs : int or None
        Requested number of workers. ``None`` or ``0`` selects all detected
        CPUs; negative values select ``cpu_count + 1 + jobs`` (so ``-1`` leaves
        one core free).

    Returns
    -------
    int
        Number of worker processes to use (always at least ``1``).
    """
    try:
        available = len(os.sched_getaffinity(0))  # type: ignore[attr-defined]
    except AttributeError:  # pragma: no cover - non-Linux platforms
        available = os.cpu_count() or 1

    if jobs is None or jobs == 0:
        return max(available, 1)
    if jobs < 0:
        return max(available + 1 + jobs, 1)
    return max(min(int(jobs), 1024), 1)


def set_worker_state(**state: Any) -> None:
    """Install read-only state inherited by forked worker processes.

    Parameters
    ----------
    **state : object
        Keyword entries stored in the module-level worker state mapping.
    """
    _WORKER_STATE.update(state)


def get_worker_state(key: str) -> Any:
    """Retrieve a value previously installed by :func:`set_worker_state`.

    Parameters
    ----------
    key : str
        State key to look up.

    Returns
    -------
    object
        The stored value.

    Raises
    ------
    KeyError
        If ``key`` was never installed in this process.
    """
    if key not in _WORKER_STATE:
        raise KeyError(
            f"Worker state '{key}' is unavailable in process {os.getpid()}. "
            "Install it with set_worker_state() before creating the pool."
        )
    return _WORKER_STATE[key]


def clear_worker_state() -> None:
    """Drop all installed worker state, releasing references for garbage collection."""
    _WORKER_STATE.clear()


def supports_fork() -> bool:
    """Report whether the ``fork`` start method is available on this platform.

    Returns
    -------
    bool
        ``True`` if processes can be forked (Linux, most BSDs).
    """
    return "fork" in mp.get_all_start_methods()


def map_tasks(
    func: Callable[[T], R],
    tasks: Sequence[T],
    jobs: int,
    label: str,
    progress: bool = True,
    stage_position: tuple[int, int] | None = None,
    detail_fn: Callable[[T], str] | None = None,
    ordered: bool = True,
) -> Iterator[R]:
    """Apply ``func`` to every task, in parallel where possible, with a progress bar.

    Falls back to in-process serial execution when ``jobs <= 1``, when fewer
    than two tasks exist, or when the platform cannot fork. Exceptions raised
    inside workers propagate to the caller.

    Parameters
    ----------
    func : callable
        Function applied to each task. Must be importable at module level and
        may read inherited state via :func:`get_worker_state`.
    tasks : Sequence
        Task descriptors; these are pickled, so keep them small.
    jobs : int
        Number of worker processes.
    label : str
        Progress bar stage label.
    progress : bool, optional
        Whether to render a live progress bar (default is ``True``).
    stage_position : tuple[int, int] or None, optional
        ``(stage_index, stage_count)`` prefix for the progress bar.
    detail_fn : callable, optional
        Maps a task to a short progress-line suffix.
    ordered : bool, optional
        If ``True``, results are yielded in task order; otherwise in completion
        order (default is ``True``).

    Yields
    ------
    object
        Each task's return value.
    """
    task_list = list(tasks)
    n_tasks = len(task_list)

    with ProgressBar(
        total=n_tasks,
        label=label,
        enabled=progress,
        stage_position=stage_position,
    ) as bar:
        if jobs <= 1 or n_tasks < 2 or not supports_fork():
            if jobs > 1 and not supports_fork():  # pragma: no cover - non-Linux
                LOGGER.warning(
                    "Platform lacks fork(); running stage '%s' serially.", label
                )
            for task in task_list:
                result = func(task)
                bar.update(1, detail=detail_fn(task) if detail_fn else "")
                yield result
            return

        n_workers = min(jobs, n_tasks)
        LOGGER.debug(
            "Stage '%s': %d tasks across %d worker processes", label, n_tasks, n_workers
        )
        context = mp.get_context("fork")

        with ProcessPoolExecutor(max_workers=n_workers, mp_context=context) as pool:
            future_to_index = {
                pool.submit(func, task): idx for idx, task in enumerate(task_list)
            }
            outstanding = set(future_to_index)
            pending: dict[int, R] = {}
            next_to_yield = 0

            while outstanding:
                # Bounded wait so the progress display keeps ticking even when a
                # single unit of work runs for minutes.
                done, outstanding = wait(
                    outstanding, timeout=_HEARTBEAT_SECONDS, return_when=FIRST_COMPLETED
                )
                if not done:
                    bar.heartbeat()
                    continue

                for future in sorted(done, key=lambda fut: future_to_index[fut]):
                    idx = future_to_index[future]
                    result = future.result()
                    task = task_list[idx]
                    bar.update(1, detail=detail_fn(task) if detail_fn else "")

                    if not ordered:
                        yield result
                        continue

                    pending[idx] = result
                    while next_to_yield in pending:
                        yield pending.pop(next_to_yield)
                        next_to_yield += 1


def chunk_ranges(
    total: int,
    jobs: int,
    min_chunk: int = 256,
    chunks_per_job: int = 4,
) -> list[tuple[int, int]]:
    """Split ``total`` items into half-open index ranges for parallel dispatch.

    Produces several chunks per worker so that uneven per-item cost still
    balances, while keeping chunks large enough that dispatch overhead stays
    negligible.

    Parameters
    ----------
    total : int
        Number of items to split.
    jobs : int
        Number of worker processes the chunks will be spread over.
    min_chunk : int, optional
        Smallest chunk size to aim for (default is ``256``).
    chunks_per_job : int, optional
        Target number of chunks per worker (default is ``4``).

    Returns
    -------
    list[tuple[int, int]]
        Half-open ``(start, stop)`` ranges covering ``[0, total)``.
    """
    if total <= 0:
        return []
    if jobs <= 1:
        return [(0, total)]

    target_chunks = max(min(jobs * chunks_per_job, total), 1)
    size = max((total + target_chunks - 1) // target_chunks, min_chunk)
    return [(start, min(start + size, total)) for start in range(0, total, size)]


def flatten(results: Iterable[Iterable[T]]) -> list[T]:
    """Concatenate an iterable of iterables into a single list.

    Parameters
    ----------
    results : Iterable of Iterable
        Per-task result collections.

    Returns
    -------
    list
        Flattened results in input order.
    """
    merged: list[T] = []
    for chunk in results:
        merged.extend(chunk)
    return merged
