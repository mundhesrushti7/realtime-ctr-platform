"""Basic tests to verify the test infrastructure."""

import pytest


def test_basic_addition():
    """Test that basic Python operations work."""
    assert 1 + 1 == 2


def test_import_ctr_platform():
    """Test that we can import from the ctr_platform package."""
    import ctr_platform

    assert ctr_platform.__version__ == "0.1.0"


@pytest.mark.unit
def test_marker_example():
    """Test that pytest markers are configured correctly."""
    assert True
