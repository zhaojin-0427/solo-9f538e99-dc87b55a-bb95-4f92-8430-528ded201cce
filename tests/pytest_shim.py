"""Tiny pytest shim so the same test file runs on a bare stdlib Python.

The CI/Docker image uses the real pytest; locally (no pip available) this
provides just the handful of markers the suite needs.
"""

import contextlib
import inspect
import traceback


class _Raises:
    def __init__(self, exc_type, match=None):
        self.exc_type = exc_type
        self.match = match

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        if exc_type is None:
            raise AssertionError(f"expected {self.exc_type.__name__}, nothing raised")
        if not issubclass(exc_type, self.exc_type):
            return False
        if self.match is not None and self.match not in str(exc):
            raise AssertionError(f"pattern {self.match!r} not found in {str(exc)!r}")
        return True


def raises(exc_type, match=None):
    return _Raises(exc_type, match)


def mark():  # pragma: no cover
    raise RuntimeError("markers are not used by this suite")


def main():
    import sys
    import test_solver  # noqa: F401

    tests = [
        (name, fn)
        for name, fn in inspect.getmembers(sys.modules["test_solver"], inspect.isfunction)
        if name.startswith("test_")
    ]
    failures = 0
    for name, fn in sorted(tests):
        try:
            fn()
        except Exception:  # noqa: BLE001
            failures += 1
            print(f"FAIL {name}")
            traceback.print_exc()
        else:
            print(f"PASS {name}")
    print(f"\n{len(tests) - failures}/{len(tests)} passed")
    sys.exit(1 if failures else 0)
