"""Tests for the precompute task registry."""

import os
import sys

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

from scripts.precompute_morpho_cache import N_TASKS, RUN_ALL_ORDER, TASKS  # noqa: E402


def test_task_registry_indices_are_stable():
    assert N_TASKS == 16
    assert sorted(TASKS) == [i for i in range(N_TASKS) if i not in (3, 4, 11)]


def test_run_all_order_covers_every_task_after_its_inputs():
    assert sorted(RUN_ALL_ORDER) == sorted(TASKS)
    pos = {t: i for i, t in enumerate(RUN_ALL_ORDER)}
    assert all(pos[5] > pos[dep] for dep in (6, 9, 15))
    assert pos[12] > pos[9]
