"""Run the tests against this checkout, and refuse to run them in an environment
where async tests would be silently misreported."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))

_missing = []
for _name in ("pytest_asyncio", "pytest_timeout"):
    try:
        __import__(_name)
    except ImportError:
        _missing.append(_name.replace("_", "-"))
if _missing:
    raise ImportError("tests cannot run: missing " + ", ".join(_missing) + " (pip install -e '.[test]')")
