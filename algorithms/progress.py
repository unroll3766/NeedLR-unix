# algorithms/progress.py
"""Shared verbosity flag for stage progress prints.

The GUI leaves VERBOSE at its default True. Headless tools (grid_search.py)
silence it unless --verbose is given, so per-tile progress lines are the only
output by default.
"""

VERBOSE = True


def info(message: str) -> None:
    """Print a stage progress message when VERBOSE is on."""
    if VERBOSE:
        print(message)
