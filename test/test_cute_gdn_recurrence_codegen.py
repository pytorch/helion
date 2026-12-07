"""CPU renders of the SM100 GDN recurrence plan (``examples/gdn_fwd_h.py``) and the generic kernel it replaces."""

from __future__ import annotations

import pytest

from helion._compiler.cute.pdl_release import generic_release_rendered
from helion._testing.cute_recurrence_host import GDN_PLAN_KIND
from helion._testing.cute_recurrence_host import gdn_code

pytestmark = pytest.mark.cpu_only


def test_gdn_recurrence_cute_pdl_stays_out_of_the_replaced_kernel() -> None:
    """The plan's host entry replaces the generic kernel's launch (``passes.pdl.whole_root_host_call``):
    ``cute_pdl`` renders no wait, release or PDL launch attribute into the generic kernel."""
    code = gdn_code(overrides={"cute_pdl": True})
    assert GDN_PLAN_KIND in code
    assert "griddepcontrol" not in code
    assert "_helion_cute_use_pdl" not in code
    assert not generic_release_rendered(code)
