"""Dependency-free progress reporting for long-running pipeline stages.

The reporter writes a single-line progress bar to ``stderr`` when attached to
an interactive terminal, and falls back to periodic log records when output is
redirected to a file (e.g., on a cluster scheduler). It is safe to use from the
parent process only; worker processes report progress implicitly by completing
their units of work.
"""

from __future__ import annotations

import logging
import os
import shutil
import sys
import threading
import time
from collections.abc import Iterable, Iterator
from types import TracebackType
from typing import TypeVar

LOGGER = logging.getLogger("reassortment_detector.progress")

T = TypeVar("T")

_BAR_FILLED = "#"
_BAR_EMPTY = "."

# Stage weights used to render the overall pipeline position (stage i of n).
PIPELINE_STAGES: tuple[str, ...] = (
    "metadata",
    "trees",
    "screening",
    "bootstrap",
    "classification",
    "reporting",
    "subtrees",
)


def progress_enabled(explicit: bool | None = None) -> bool:
    """Decide whether live progress bars should be rendered.

    Parameters
    ----------
    explicit : bool or None, optional
        Explicit user preference. ``None`` means auto-detect.

    Returns
    -------
    bool
        ``True`` if a live progress bar should be drawn on ``stderr``.
    """
    if explicit is not None:
        return explicit
    if os.environ.get("REASSORTMENT_NO_PROGRESS"):
        return False
    try:
        return bool(sys.stderr.isatty())
    except (AttributeError, ValueError):  # pragma: no cover - detached stderr
        return False


class ProgressBar:
    """Thread-safe single-line progress bar with ETA estimation.

    Parameters
    ----------
    total : int
        Total number of work units. Values below 1 disable the bar.
    label : str
        Short stage label shown at the start of the line.
    enabled : bool, optional
        If ``False``, no terminal output is produced; periodic log records are
        emitted instead (default is ``True``).
    stage_position : tuple[int, int] or None, optional
        ``(stage_index, stage_count)`` rendered as a ``[2/7]`` prefix.
    log_interval : float, optional
        Minimum seconds between fallback log records (default is ``30.0``).
    stream : object, optional
        Writable stream receiving the bar (default is ``sys.stderr``).
    """

    def __init__(
        self,
        total: int,
        label: str,
        enabled: bool = True,
        stage_position: tuple[int, int] | None = None,
        log_interval: float = 30.0,
        stream: object | None = None,
    ) -> None:
        self.total = max(int(total), 0)
        self.label = label
        self.enabled = bool(enabled) and self.total > 0
        self.stage_position = stage_position
        self.log_interval = float(log_interval)
        self._stream = stream if stream is not None else sys.stderr
        self._count = 0
        self._detail = ""
        self._lock = threading.Lock()
        self._start = time.monotonic()
        self._last_render = 0.0
        self._last_log = self._start
        self._closed = False

    def __enter__(self) -> ProgressBar:
        """Begin the stage and draw the initial empty bar.

        Returns
        -------
        ProgressBar
            This progress bar instance.
        """
        if self.total > 0:
            LOGGER.debug("Stage '%s' started (%d units)", self.label, self.total)
            self._render(force=True)
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        """Finalize the bar, leaving a completed line in the terminal."""
        self.close()

    def update(self, increment: int = 1, detail: str = "") -> None:
        """Advance the bar by ``increment`` completed units.

        Parameters
        ----------
        increment : int, optional
            Number of newly completed work units (default is ``1``).
        detail : str, optional
            Short suffix describing the most recent unit (e.g., a segment pair).
        """
        with self._lock:
            self._count = min(self._count + int(increment), self.total)
            if detail:
                self._detail = detail
        self._render()

    def heartbeat(self) -> None:
        """Refresh the display without advancing the counter.

        Stages whose units take minutes each would otherwise print nothing
        between completions, which looks like a hang in a log file. Call this
        periodically while waiting.
        """
        self._render(force=True)

    def close(self) -> None:
        """Complete the stage and emit a final summary line."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
        elapsed = time.monotonic() - self._start
        if self.enabled:
            # The final bar line already reports the stage's size and duration.
            self._write(self._compose(final=True) + "\n")
        elif self.total > 0:
            LOGGER.info(
                "Stage '%s' finished: %d of %d in %s",
                self.label,
                self._count,
                self.total,
                format_duration(elapsed),
            )

    def _render(self, force: bool = False) -> None:
        """Redraw the bar, throttled to at most ~10 updates per second.

        Parameters
        ----------
        force : bool, optional
            Redraw even if the throttle interval has not elapsed.
        """
        now = time.monotonic()
        if self.enabled:
            if force or now - self._last_render >= 0.1 or self._count == self.total:
                self._last_render = now
                self._write("\r" + self._compose(final=False))
            return

        # Intentionally independent of `force`: the opening render would otherwise
        # log a redundant 0% line for every stage, while a heartbeat during a long
        # stage should still be rate-limited to `log_interval`.
        if self.total > 0 and now - self._last_log >= self.log_interval:
            self._last_log = now
            LOGGER.info(
                "Stage '%s': %d/%d (%.0f%%), %s elapsed%s",
                self.label,
                self._count,
                self.total,
                100.0 * self._count / self.total,
                format_duration(now - self._start),
                f" - {self._detail}" if self._detail else "",
            )

    def _compose(self, final: bool) -> str:
        """Build the full progress line.

        Parameters
        ----------
        final : bool
            ``True`` when composing the terminal line of the stage.

        Returns
        -------
        str
            Rendered progress line padded to the terminal width.
        """
        elapsed = time.monotonic() - self._start
        frac = (self._count / self.total) if self.total else 1.0
        stage = ""
        if self.stage_position is not None:
            stage = f"[{self.stage_position[0]}/{self.stage_position[1]}] "

        if final:
            tail = f"in {format_duration(elapsed)}"
        elif self._count > 0 and frac < 1.0:
            remaining = elapsed * (1.0 - frac) / frac
            tail = f"eta {format_duration(remaining)}"
        else:
            tail = f"{format_duration(elapsed)} elapsed"

        width = _bar_width()
        head = f"{stage}{self.label} "
        counter = f" {self._count}/{self.total} ({frac * 100:5.1f}%) {tail}"
        detail = f" {self._detail}" if self._detail and not final else ""
        bar_len = max(width - len(head) - len(counter) - len(detail) - 2, 8)
        filled = int(round(bar_len * frac))
        bar = _BAR_FILLED * filled + _BAR_EMPTY * (bar_len - filled)
        line = f"{head}|{bar}|{counter}{detail}"
        return line[:width].ljust(width)

    def _write(self, text: str) -> None:
        """Write raw text to the progress stream, ignoring stream errors.

        Parameters
        ----------
        text : str
            Text to write.
        """
        try:
            self._stream.write(text)  # type: ignore[attr-defined]
            self._stream.flush()  # type: ignore[attr-defined]
        except (OSError, ValueError, AttributeError):  # pragma: no cover
            self.enabled = False


def iter_with_progress(
    items: Iterable[T],
    label: str,
    total: int | None = None,
    enabled: bool = True,
    stage_position: tuple[int, int] | None = None,
) -> Iterator[T]:
    """Iterate over ``items`` while drawing a progress bar.

    Parameters
    ----------
    items : Iterable
        Source iterable.
    label : str
        Stage label.
    total : int or None, optional
        Number of items; inferred via ``len`` when omitted.
    enabled : bool, optional
        Whether to render a live bar (default is ``True``).
    stage_position : tuple[int, int] or None, optional
        ``(stage_index, stage_count)`` prefix.

    Yields
    ------
    object
        Each item of ``items``, unchanged.
    """
    if total is None:
        try:
            total = len(items)  # type: ignore[arg-type]
        except TypeError:
            total = 0

    with ProgressBar(
        total=total,
        label=label,
        enabled=enabled,
        stage_position=stage_position,
    ) as bar:
        for item in items:
            yield item
            bar.update(1)


def format_duration(seconds: float) -> str:
    """Format a duration in seconds as a compact human-readable string.

    Parameters
    ----------
    seconds : float
        Duration in seconds.

    Returns
    -------
    str
        Formatted duration such as ``45s``, ``3m12s``, or ``1h04m``.
    """
    seconds = max(float(seconds), 0.0)
    if seconds < 60.0:
        return f"{seconds:.0f}s"
    minutes, secs = divmod(int(round(seconds)), 60)
    if minutes < 60:
        return f"{minutes}m{secs:02d}s"
    hours, minutes = divmod(minutes, 60)
    return f"{hours}h{minutes:02d}m"


def _bar_width() -> int:
    """Return the usable terminal width for progress rendering.

    Returns
    -------
    int
        Terminal width in columns, clamped to ``[40, 120]``.
    """
    try:
        cols = shutil.get_terminal_size(fallback=(80, 24)).columns
    except (OSError, ValueError):  # pragma: no cover
        cols = 80
    return max(40, min(int(cols) - 1, 120))
