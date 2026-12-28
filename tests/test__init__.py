import importlib
import json
import os
import stat
import sys
from pathlib import Path
from unittest.mock import patch

import pytest


def test__init():
    import kwave

    try:
        with pytest.raises(NotImplementedError):
            with patch("platform.system", lambda: "Unknown"):
                importlib.reload(kwave)
    finally:
        # The failed reload above left kwave.PLATFORM = "unknown" in module
        # state (line where PLATFORM is set ran before the NotImplementedError).
        # Reload once more without the patch so subsequent tests see a valid
        # PLATFORM / URL_DICT pair.
        importlib.reload(kwave)


def _seed_binary(binary_path, binary_name, url, *, mode=0o644):
    """Write a fake binary at the given path + matching metadata file."""
    binary_path.mkdir(parents=True, exist_ok=True)
    filepath = binary_path / binary_name
    filepath.write_bytes(b"fake-binary-payload")
    filepath.chmod(mode)
    import kwave

    metadata = {
        "url": url,
        "version": url.rsplit("/", 2)[-2],
        "file_hash": kwave._hash_file(str(filepath)),
    }
    (binary_path / f"{binary_name}_metadata.json").write_text(json.dumps(metadata))
    return filepath


@pytest.mark.skipif(sys.platform == "win32", reason="exec bit is meaningless on Windows")
def test_download_sets_executable_bit(tmp_path, monkeypatch):
    """Regression for #740 — urlretrieve creates files at 0644 and the C++
    backend fails with Permission denied (exit 126) when the executor invokes
    the binary."""
    import kwave

    monkeypatch.setattr(kwave, "BINARY_PATH", tmp_path)

    test_url = next(urls[0] for urls in kwave.URL_DICT[kwave.PLATFORM].values() if urls)
    created = {}

    def fake_urlretrieve(url, dest):
        # Capture the actual destination chosen by download_binaries instead
        # of re-deriving it from the URL — the unified release v1.4.2+ tags
        # assets with a platform suffix (e.g. -linux) that the package
        # strips when computing the local install filename, so URL-tail
        # inference is no longer correct (and never should have been).
        created["dest"] = dest
        with open(dest, "wb") as f:
            f.write(b"fake-binary-payload")
        os.chmod(dest, 0o644)

    monkeypatch.setattr(kwave, "urlretrieve", fake_urlretrieve)
    monkeypatch.setattr(kwave, "URL_DICT", {kwave.PLATFORM: {"test": [test_url]}})

    kwave.download_binaries(kwave.PLATFORM, "test")

    binary_filepath = Path(created["dest"])
    assert binary_filepath.exists()
    mode = os.stat(binary_filepath).st_mode
    assert mode & stat.S_IXUSR, "owner exec bit not set after download"
    assert mode & stat.S_IXGRP, "group exec bit not set after download"
    assert mode & stat.S_IXOTH, "other exec bit not set after download"


@pytest.mark.skipif(sys.platform == "win32", reason="exec bit is meaningless on Windows")
def test_existing_non_executable_binary_is_healed(tmp_path, monkeypatch):
    """Regression for #740 — users with a cached non-executable binary from a
    pre-fix install would otherwise stay broken across upgrades because
    _is_binary_present skips re-download for valid cached binaries."""
    import kwave

    monkeypatch.setattr(kwave, "BINARY_PATH", tmp_path)

    test_url = next(urls[0] for urls in kwave.URL_DICT[kwave.PLATFORM].values() if urls)
    filename = test_url.rsplit("/", 1)[-1]
    binary_filepath = _seed_binary(tmp_path, filename, test_url, mode=0o644)
    pre_mode = os.stat(binary_filepath).st_mode
    assert not (pre_mode & stat.S_IXUSR), "test fixture should start without exec bit"

    monkeypatch.setattr(kwave, "URL_DICT", {kwave.PLATFORM: {"test": [test_url]}})

    assert kwave._is_binary_present(filename, "test") is True

    post_mode = os.stat(binary_filepath).st_mode
    assert post_mode & stat.S_IXUSR, "owner exec bit not healed on cache hit"
    assert post_mode & stat.S_IXGRP, "group exec bit not healed on cache hit"
    assert post_mode & stat.S_IXOTH, "other exec bit not healed on cache hit"


def test_binary_release_falls_back_before_v090():
    import kwave

    repo, tag, url = kwave.resolve_binary_release("0.7.0")
    assert repo == "kspacefirstorder-unified"
    assert tag == "v1.4.2"
    assert url == "https://github.com/waltsims/kspacefirstorder-unified/releases/download/v1.4.2/"
    _, current_tag, current_url = kwave.resolve_binary_release(kwave.__version__)
    assert kwave.BINARY_VERSION == current_tag
    omp_urls = kwave.URL_DICT["linux"]["omp"]
    assert omp_urls[0].startswith(current_url)


def test_binary_release_uses_k_wave_python_from_v090():
    import kwave

    repo, tag, url = kwave.resolve_binary_release("0.9.0")
    assert repo == "k-wave-python"
    assert tag == "v0.9.0"
    assert url == "https://github.com/waltsims/k-wave-python/releases/download/v0.9.0/"

    preferred = url + "kspaceFirstOrder-OMP-linux"
    fallback = kwave._fallback_binary_url(preferred)
    expected_fallback = "https://github.com/waltsims/kspacefirstorder-unified/releases/download/v1.4.2/kspaceFirstOrder-OMP-linux"
    assert fallback == expected_fallback
    assert kwave._download_url_candidates(preferred) == [preferred, fallback]
    # Unified-repo URLs are already the fallback; they are not rewritten again.
    assert kwave._fallback_binary_url(fallback) is None


def test_download_retries_unified_release_when_kwave_asset_is_missing(tmp_path, monkeypatch):
    import urllib.error

    import kwave

    monkeypatch.setattr(kwave, "BINARY_PATH", tmp_path)
    preferred = "https://github.com/waltsims/k-wave-python/releases/download/v0.9.0/kspaceFirstOrder-OMP-linux"
    fallback = kwave._fallback_binary_url(preferred)
    seen = []

    def fake_urlretrieve(url, dest):
        seen.append(url)
        if url == preferred:
            raise urllib.error.HTTPError(url, 404, "Not Found", hdrs=None, fp=None)
        with open(dest, "wb") as f:
            f.write(b"fallback-binary")

    monkeypatch.setattr(kwave, "urlretrieve", fake_urlretrieve)
    monkeypatch.setattr(kwave, "URL_DICT", {kwave.PLATFORM: {"omp": [preferred]}})

    kwave.download_binaries(kwave.PLATFORM, "omp")

    assert seen == [preferred, fallback]
    installed = tmp_path / "kspaceFirstOrder-OMP"
    assert installed.read_bytes() == b"fallback-binary"
    metadata = json.loads((tmp_path / "kspaceFirstOrder-OMP_metadata.json").read_text())
    assert metadata["url"] == fallback
    assert metadata["version"] == "v1.4.2"


if __name__ == "__main__":
    pytest.main([__file__])
