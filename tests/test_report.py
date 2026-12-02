"""report.fill replaces only the generated README sections."""

import pytest

from pendulum_sac import report

README = """# Title
Hand-written intro.
<!-- generated:results -->
old table
<!-- /generated:results -->
Hours spent: TODO (Mate)
<!-- generated:timings -->
<!-- /generated:timings -->
"""


def test_fill_replaces_only_marked_sections():
    out = report.fill(README, {"results": "| new | table |", "timings": "12 s"})
    assert "old table" not in out
    assert "<!-- generated:results -->\n| new | table |\n<!-- /generated:results -->" in out
    assert "<!-- generated:timings -->\n12 s\n<!-- /generated:timings -->" in out
    assert out.startswith("# Title\nHand-written intro.\n")
    assert "Hours spent: TODO (Mate)" in out


def test_fill_handles_empty_sections():
    empty = "a\n<!-- generated:x -->\n<!-- /generated:x -->\nb\n"
    assert report.fill(empty, {"x": "filled"}) == "a\n<!-- generated:x -->\nfilled\n<!-- /generated:x -->\nb\n"


def test_fill_is_idempotent():
    blocks = {"results": "| a |", "timings": "1 s"}
    once = report.fill(README, blocks)
    assert report.fill(once, blocks) == once


def test_fill_refuses_a_missing_section():
    with pytest.raises(KeyError):
        report.fill(README, {"setup": "x"})


def test_setup_section_lists_the_exact_pins():
    text = report.block_setup()
    for pkg in ["gymnasium", "stable-baselines3", "torch", "numpy", "pandas", "matplotlib"]:
        assert pkg in text
    assert "Python 3.12" in text
