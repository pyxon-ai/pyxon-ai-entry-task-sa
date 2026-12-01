import os

import pytest


def pytest_collection_modifyitems(config, items):
    """Live tests hit the real provider (cost, network); they run only on request."""
    if os.getenv("RUN_LIVE_TESTS") == "1":
        return
    skip = pytest.mark.skip(reason="live provider test: set RUN_LIVE_TESTS=1 to run")
    for item in items:
        if "live" in item.keywords:
            item.add_marker(skip)
