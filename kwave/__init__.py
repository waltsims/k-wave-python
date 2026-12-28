import hashlib
import json
import logging
import os
import platform
import stat
import warnings
from pathlib import Path
from typing import List
from urllib.error import URLError
from urllib.request import urlretrieve

# Test installation with:
# python3 -m pip install -i https://test.pypi.org/simple/ --extra-index-url=https://pypi.org/simple/ k-Wave-python==0.3.0
__version__ = "0.7.0"

# Constants and Configurations
URL_BASE = "https://github.com/waltsims/"
# C++ binaries move onto this repo's GitHub Releases at v0.9.0. Until then,
# master/dev installs keep the last standalone unified-repo release so
# `import kwave` still works before a k-wave-python tag with assets exists.
_KWAVE_BINARY_RELEASE_FROM = "0.9.0"
_FALLBACK_BINARY_REPO = "kspacefirstorder-unified"
_FALLBACK_BINARY_VERSION = "v1.4.2"


def _version_tuple(version: str) -> tuple[int, ...]:
    parts = []
    for token in version.lstrip("v").replace("-", ".").split("."):
        if token.isdigit():
            parts.append(int(token))
        else:
            break
    return tuple(parts)


def resolve_binary_release(package_version: str = __version__) -> tuple[str, str, str]:
    """Return ``(repo, tag, base_url)`` for C++ binary downloads.

    From ``_KWAVE_BINARY_RELEASE_FROM`` onward, assets live on
    ``waltsims/k-wave-python`` under the package tag (``v0.9.0``, …).
    Earlier versions, including unreleased master, resolve to the last
    ``kspacefirstorder-unified`` release.
    """
    if _version_tuple(package_version) >= _version_tuple(_KWAVE_BINARY_RELEASE_FROM):
        tag = f"v{package_version.lstrip('v')}"
        repo = "k-wave-python"
    else:
        tag = _FALLBACK_BINARY_VERSION
        repo = _FALLBACK_BINARY_REPO
    return repo, tag, f"{URL_BASE}{repo}/releases/download/{tag}/"


_, BINARY_VERSION, _BINARY_RELEASE_URL = resolve_binary_release()
# CUDA binary covers compute capability 7.5+ (Turing through every Blackwell
# variant: B200/GB200, B300/GB300, Jetson Thor, RTX 50xx, RTX PRO 6000
# Blackwell, GB10/DGX Spark).
PLATFORM = platform.system().lower()

if PLATFORM not in ["linux", "windows", "darwin"]:
    raise NotImplementedError(f"k-wave-python is currently unsupported on this operating system: {PLATFORM}.")

# darwin C++ binary is arm64-only; universal2 coverage tracked for v0.11.0
DARWIN_BINARY_ARCH = "arm64"
_darwin_unsupported = PLATFORM == "darwin" and platform.machine() != DARWIN_BINARY_ARCH
if _darwin_unsupported:
    warnings.warn(
        f"k-wave-python's macOS C++ binary is {DARWIN_BINARY_ARCH}-only. "
        f"Detected {platform.machine()} — the C++ backend (backend='cpp') will not run on this machine. "
        "Use backend='python' instead. Universal2 (Intel + Apple Silicon) coverage is tracked for v0.11.0.",
        RuntimeWarning,
        stacklevel=2,
    )

# TODO: install directly in to /bin/ directory system directory is no longer needed
# TODO: deprecate in 0.5.0
BINARY_PATH = Path(__file__).parent / "bin" / PLATFORM
BINARY_DIR = BINARY_PATH  # add alias for BINARY_PATH for now


# Windows runtime DLLs shipped alongside both .exe files in the unified v1.4.2
# release. The full bundle is downloaded for either backend selection because we
# don't know at install time which the user will invoke. Verified against the
# v1.4.2 release asset manifest (21 DLLs).
WINDOWS_DLLS = [
    # CUDA runtime (CUDA 13.0 — used by the CUDA backend)
    "cudart64_13.dll",
    "cufft64_12.dll",
    # FFTW3 (used by the OMP backend)
    "fftw3.dll",
    "fftw3f.dll",
    "fftw3l.dll",
    # HDF5 + szip + zlib (from vcpkg; used by both backends)
    "aec.dll",
    "hdf5.dll",
    "hdf5_hl.dll",
    "szip.dll",
    "zlib1.dll",
    # OpenMP runtime (used by the OMP backend)
    "vcomp140.dll",
    # MSVC CRT (Concurrency Runtime + C++ stdlib + C runtime)
    "concrt140.dll",
    "msvcp140.dll",
    "msvcp140_1.dll",
    "msvcp140_2.dll",
    "msvcp140_atomic_wait.dll",
    "msvcp140_codecvt_ids.dll",
    "vccorlib140.dll",
    "vcruntime140.dll",
    "vcruntime140_1.dll",
    "vcruntime140_threads.dll",
]

EXECUTABLE_PREFIX = "kspaceFirstOrder-"
ARCHITECTURES = ["omp", "cuda"]


def _platform_binary_url(platform_name: str, architecture: str) -> list:
    """URLs for a backend on a given platform from the resolved binary release.

    Takes ``platform_name`` explicitly so ``URL_DICT`` is correct for every OS
    key, not just the host's. ``_darwin_unsupported`` only suppresses URLs
    when actually running on darwin — building ``URL_DICT["darwin"]`` from a
    Linux host still yields the canonical darwin asset URL.
    """
    if architecture == "cuda" and platform_name == "darwin":
        return []
    if platform_name == "darwin" and platform_name == PLATFORM and _darwin_unsupported:
        return []
    backend = "CUDA" if architecture == "cuda" else "OMP"
    ext = ".exe" if platform_name == "windows" else ""
    exe_url = f"{_BINARY_RELEASE_URL}{EXECUTABLE_PREFIX}{backend}-{platform_name}{ext}"
    # Shared runtime DLLs ship with the OMP entry only — both backends find
    # them at the same BINARY_PATH, so attaching to both would download the
    # full 21-DLL bundle twice on first install.
    dll_urls = [_BINARY_RELEASE_URL + dll for dll in WINDOWS_DLLS] if platform_name == "windows" and architecture == "omp" else []
    return [exe_url] + dll_urls


def _fallback_binary_url(url: str) -> str | None:
    """Map a k-wave-python release asset URL onto the last unified-repo release."""
    prefix = f"{URL_BASE}k-wave-python/releases/download/"
    if not url.startswith(prefix):
        return None
    asset_name = url.rsplit("/", 1)[-1]
    return f"{URL_BASE}{_FALLBACK_BINARY_REPO}/releases/download/{_FALLBACK_BINARY_VERSION}/{asset_name}"


def _download_url_candidates(url: str) -> list[str]:
    fallback = _fallback_binary_url(url)
    return [url, fallback] if fallback else [url]


URL_DICT = {plat: {arch: _platform_binary_url(plat, arch) for arch in ARCHITECTURES} for plat in ["linux", "darwin", "windows"]}


def _local_filename(asset_name: str) -> str:
    """Map a unified-release asset name to the local install filename.

    The unified release tags platform binaries with the platform name
    (e.g. ``kspaceFirstOrder-CUDA-linux``, ``kspaceFirstOrder-OMP-windows.exe``)
    to disambiguate them in the GitHub asset list. Consumer code expects the
    bare backend name (``kspaceFirstOrder-CUDA``, ``kspaceFirstOrder-OMP``,
    plus ``.exe`` on Windows). Non-prefixed assets (DLLs, etc.) pass through.
    """
    if not asset_name.startswith(EXECUTABLE_PREFIX):
        return asset_name
    backend = asset_name.split("-", 2)[1]
    ext = ".exe" if asset_name.endswith(".exe") else ""
    return f"{EXECUTABLE_PREFIX}{backend}{ext}"


def _hash_file(filepath: str) -> str:
    buf_size = 65536  # 64kb chunks
    md5 = hashlib.md5()

    with open(filepath, "rb") as f:
        while True:
            data = f.read(buf_size)
            if not data:
                break
            md5.update(data)
    return md5.hexdigest()


def _ensure_executable(binary_filepath) -> None:
    # Self-heal the executable bit on Linux/macOS. urlretrieve creates files
    # at 0644, and prior versions of this package didn't fix that up, so users
    # upgrading with a cached non-executable binary on disk would otherwise
    # stay stuck (the cache check below returns True and skips re-download).
    # Any OS-level failure here (broken symlink, read-only FS, wrong ownership,
    # TOCTOU race) is degraded to a warning so it never aborts `import kwave`.
    if PLATFORM == "windows":
        return
    try:
        current_mode = os.stat(binary_filepath).st_mode
        desired_mode = current_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH
        if current_mode == desired_mode:
            return
        os.chmod(binary_filepath, desired_mode)
    except OSError:  # pragma: no cover - defensive; degrades to warning, never fatal
        # Don't abort import. The user can chmod +x manually or reinstall
        # into a writable location.
        logging.warning(
            "kwave: cannot set executable bit on %s — backend='cpp' may fail with Permission denied. Run `chmod +x` manually or reinstall.",
            binary_filepath,
        )


def _is_binary_present(binary_name: str, binary_type: str) -> bool:
    binary_filepath = BINARY_PATH / binary_name
    binary_file_exists = os.path.exists(binary_filepath)
    if not binary_file_exists:
        return False

    if binary_type is None:
        # this is non-kwave windows binary
        # it already exists according to the check above
        return True
    existing_metadata_path = BINARY_PATH / f"{binary_name}_metadata.json"

    if not os.path.exists(existing_metadata_path):
        # metadata does not exist => binaries may or may not exist
        # Let's play safe and claim they don't exist
        # This will trigger binary download and generation of binary metadata
        return False
    existing_metadata = json.loads(Path(existing_metadata_path).read_text())

    # If metadata was somehow corrupted
    file_hash = _hash_file(binary_filepath)
    if existing_metadata["file_hash"] != file_hash:
        return False

    # If there is a new binary. Cached unified-repo URLs stay valid while a
    # k-wave-python release is still missing assets and downloads fell back.
    latest_urls = URL_DICT[PLATFORM][binary_type]
    acceptable = set(latest_urls)
    acceptable.update(fallback for url in latest_urls if (fallback := _fallback_binary_url(url)))
    if existing_metadata["url"] not in acceptable:
        return False

    _ensure_executable(binary_filepath)

    # No need to check `version` field for now
    # because we version is already present in the URL
    return True


def binaries_present() -> bool:
    """
    Check if binaries are present
    Returns:
        bool, True if binaries are present, False otherwise

    """
    binary_list = []
    for binary_type in ARCHITECTURES:
        for url in URL_DICT[PLATFORM][binary_type]:
            binary_list.append((_local_filename(url.split("/")[-1]), binary_type))

    missing_binaries: List[str] = []

    for binary_name, binary_type in binary_list:
        if not _is_binary_present(binary_name, binary_type):
            missing_binaries.append(binary_name)

    if len(missing_binaries) > 0:
        missing_binaries_str = ", ".join(missing_binaries)
        logging.log(
            logging.INFO,
            f"Following binaries were not found: {missing_binaries_str}"
            "If this is first time you're running k-wave-python, "
            "binaries will be downloaded automatically.",
        )

    return len(missing_binaries) == 0


def _record_binary_metadata(binary_version: str, binary_filepath: str, binary_url: str, filename: str) -> None:
    # note: version is not immediately useful at the moment
    # because it is already present in the url and we use url to understand if versions match
    # However, let's record it anyway. Maybe it will be useful in the future.
    metadata = {"url": binary_url, "version": binary_version, "file_hash": _hash_file(binary_filepath)}
    metadata_filename = f"{filename}_metadata.json"
    metadata_filepath = BINARY_PATH / metadata_filename
    with open(metadata_filepath, "w") as outfile:
        json.dump(metadata, outfile, indent=4)


def download_binaries(system_os: str, bin_type: str):
    """
    Download binary from release url
    Args:
        system_os: string, current system type
        bin_type: string of "OMP" or "CUDA"

    Returns:
        None

    """
    for url in URL_DICT[system_os][bin_type]:
        # Extract the asset name from the GitHub release URL, then map it to
        # the local install filename consumer code expects (see _local_filename).
        asset_name = url.split("/")[-1]
        filename = _local_filename(asset_name)

        logging.log(logging.INFO, f"Downloading {asset_name} -> {filename} in {BINARY_PATH}...")

        # Create the directory if it does not yet exist
        os.makedirs(BINARY_PATH, exist_ok=True)

        # Download the binary file. Prefer the resolved release URL; if that
        # asset is missing (release still publishing, or a tag without
        # binaries yet), retry the last unified-repo URL.
        binary_filepath = os.path.join(BINARY_PATH, filename)
        last_error = None
        downloaded = False
        for candidate in _download_url_candidates(url):
            candidate_version = candidate.split("/")[-2]
            try:
                urlretrieve(candidate, binary_filepath)
                _ensure_executable(binary_filepath)
                _record_binary_metadata(
                    binary_version=candidate_version, binary_filepath=binary_filepath, binary_url=candidate, filename=filename
                )
                downloaded = True
                break
            except TimeoutError as exc:
                last_error = exc
                logging.log(
                    logging.WARN,
                    f"Download of {filename} timed out. "
                    "This can be due to slow internet connection. "
                    "Partially downloaded files will be removed.",
                )
                try:
                    os.remove(BINARY_PATH)
                except Exception:
                    folder_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "bin")
                    logging.warning(
                        "Error occurred while removing partially downloaded binary. "
                        f"Please manually delete the `{folder_path}` folder which "
                        "can be found in your virtual environment."
                    )
            except URLError as exc:
                last_error = exc
                logging.log(logging.INFO, f"Download of {candidate} failed ({exc}); trying fallback if available.")
        if not downloaded and last_error is not None and not isinstance(last_error, TimeoutError):
            raise last_error


def install_binaries():
    for binary_type in ARCHITECTURES:
        download_binaries(PLATFORM, binary_type)


if not binaries_present():
    install_binaries()
