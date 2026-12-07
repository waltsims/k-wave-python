import os
import subprocess

import pytest

import kwave


@pytest.fixture(autouse=True)
def isolated_array_directory(tmp_path, monkeypatch):
    """Keep mapping-based plan artifacts inside each test's temporary directory."""
    monkeypatch.chdir(tmp_path)


@pytest.fixture
def cpp_available():
    suffix = ".exe" if kwave.PLATFORM == "windows" else ""
    binary = kwave.BINARY_PATH / ("kspaceFirstOrder-OMP" + suffix)
    try:
        subprocess.run([str(binary), "--version"], capture_output=True, text=True, check=True, timeout=10)
    except (OSError, subprocess.SubprocessError) as exc:
        if os.environ.get("KWPY_REQUIRE_CPP") == "1":
            pytest.fail(f"C++ runtime required for these tests: {exc}")
        pytest.skip(f"C++ runtime unavailable: {exc}")
