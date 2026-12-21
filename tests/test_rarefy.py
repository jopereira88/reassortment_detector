"""Tests for the rarefaction sampler.

A flaw in the draw would not crash anything: it would quietly make the windows
differ in something other than density and invalidate the whole experiment. So
the properties pinned here are the ones the test's logic rests on.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pandas as pd
import pytest

SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"
sys.path.insert(0, str(SCRIPTS))
_spec = importlib.util.spec_from_file_location("rarefy_windows", SCRIPTS / "rarefy_windows.py")
rarefy = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rarefy)


def _assemblies() -> pd.DataFrame:
    """Forty assemblies per window over three windows."""
    rows = []
    for start in (2010, 2015, 2020):
        for i in range(40):
            rows.append({"assembly": f"A{start}_{i}", "year": start + i % 5, "ha": "H3"})
    return pd.DataFrame(rows).set_index("assembly")


def test_a_draw_has_the_requested_size_and_stays_inside_its_window() -> None:
    frame = _assemblies()
    sample = rarefy.draw_sample(frame, 2015, 5, 25, seed=1)
    assert len(sample) == 25
    assert len(set(sample)) == 25, "drawn without replacement"
    years = frame.loc[sample, "year"]
    assert years.between(2015, 2019).all()


def test_every_window_yields_the_same_n_so_only_density_can_differ() -> None:
    frame = _assemblies()
    sizes = {s: len(rarefy.draw_sample(frame, s, 5, 30, seed=2)) for s in (2010, 2015, 2020)}
    assert set(sizes.values()) == {30}


def test_a_draw_is_reproducible_and_seeds_differ() -> None:
    frame = _assemblies()
    a = rarefy.draw_sample(frame, 2020, 5, 20, seed=1)
    assert a == rarefy.draw_sample(frame, 2020, 5, 20, seed=1)
    assert a != rarefy.draw_sample(frame, 2020, 5, 20, seed=2)


def test_windows_sharing_a_seed_draw_independently() -> None:
    # Seeding from the seed alone would give two windows the same positional
    # draw, correlating their noise; seeding from (seed, start) must not.
    frame = _assemblies()
    pos_a = [int(x.split("_")[1]) for x in rarefy.draw_sample(frame, 2010, 5, 20, seed=1)]
    pos_b = [int(x.split("_")[1]) for x in rarefy.draw_sample(frame, 2015, 5, 20, seed=1)]
    assert pos_a != pos_b


def test_a_window_too_small_is_refused_rather_than_resampled() -> None:
    # Sampling with replacement would duplicate genomes and fake density, which
    # is the very thing being removed.
    with pytest.raises(ValueError, match="fewer than the n=50"):
        rarefy.draw_sample(_assemblies(), 2010, 5, 50, seed=1)


def test_default_n_is_the_smallest_window_rounded_down_to_ten() -> None:
    frame = _assemblies().iloc[:-7]  # leaves 33 in the last window
    assert rarefy.default_n(frame, [2010, 2015, 2020], 5) == 30


def test_the_runner_skips_finished_draws_and_names_every_run() -> None:
    manifest = pd.DataFrame(
        [{"name": "w2020_s1", "members": "/tmp/m.tsv"}]
    )
    script = rarefy.runner_script(
        manifest, Path("/o"), Path("/t"), Path("/c.yaml"), "standard_95",
        6, Path("/py"), Path("/src"), Path("/repo"),
    )
    assert "if [ ! -f /o/runs/w2020_s1/relative_metrics.tsv ]" in script
    assert "NS=$TREES/NS.treefile" in script, "NS ships a .treefile, not a .contree"
    assert "--skip-subtrees" in script
    # The log is redirected into runs/ before the pipeline would create it.
    assert script.index("mkdir -p /o/runs") < script.index("w2020_s1.log")
