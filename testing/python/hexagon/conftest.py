"""Hooks for the Hexagon tests.

Arch-matched runs
-----------------
Many tests take an ``arch`` parameter (``"v73"``, ``"hexagonv79"`` or ``79``)
and compile for that architecture themselves, whatever the environment says.
The full suite is run once per device environment (``env.sh v79`` and
``env.sh v73``), so without care every such case would run twice with an
identical result. When the environment selects a DSP architecture
(``HEXAGON_DSP_ARCH``, else ``DSP_ARCH``), each ``arch`` case is collected by
exactly one of the two suites and deselected in the other:

* an environment newer than v75 (the v79 suite) owns every arch newer than v75;
* an environment at v75 or older (the v73 suite) owns v75 and older.

So every arch is still owned by some suite. Only the parameter named ``arch``
is considered: it is the compile target of the case. Parameters that describe
an environment or an expected result (``environment``, ``explicit``,
``configured``, ``value``, ``mcpu``, ...) are left alone, and tests without an
``arch`` parameter, including the device tests that run on the attached
device, are unaffected. With no DSP arch in the environment (a plain host run)
everything runs; ``TL_HEXAGON_ALL_ARCHES=1`` also runs everything.
"""

import os
import re

import pytest

_ARCH = re.compile(r"^(?:hexagon)?v?(\d+)$")
# The newest architecture that the v73 suite owns.
_OLDER_SUITE_NEWEST = 75


def _arch_number(value):
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        match = _ARCH.match(value.strip().lower())
        if match:
            return int(match.group(1))
    return None


def pytest_collection_modifyitems(config, items):
    if os.environ.get("TL_HEXAGON_ALL_ARCHES") == "1":
        return
    environment = _arch_number(os.environ.get("HEXAGON_DSP_ARCH") or os.environ.get("DSP_ARCH") or "")
    if environment is None:
        return
    newer_suite = environment > _OLDER_SUITE_NEWEST
    kept, deselected = [], []
    for item in items:
        callspec = getattr(item, "callspec", None)
        arch = _arch_number(callspec.params["arch"]) if callspec is not None and "arch" in callspec.params else None
        if arch is not None and (arch > _OLDER_SUITE_NEWEST) != newer_suite:
            deselected.append(item)
        else:
            kept.append(item)
    if deselected:
        config.hook.pytest_deselected(items=deselected)
        items[:] = kept


@pytest.hookimpl(trylast=True)
def pytest_runtest_teardown(item, nextitem):
    # A kernel's device session holds the device, and the device lock that
    # parallel workers share, until it closes; a later call reopens it. Close
    # the sessions a test leaves open, so an idle worker holds nothing.
    from tilelang.hexagon.runtime.adapter import HexagonKernelAdapter

    HexagonKernelAdapter.close_all()
