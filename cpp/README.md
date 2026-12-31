# C++/CUDA solver

This directory holds the k-Wave C++ backends that `kwave` invokes for `backend="cpp"`. The Python package stays in `kwave/`; solver source, CMake projects, and native build helpers live here.

The trees were folded in from [waltsims/kspacefirstorder-unified](https://github.com/waltsims/kspacefirstorder-unified) (`main`). Each platform/backend variant is still a separate CMake project so the existing multi-platform CI can build them unchanged. A later pass can unify the sources; this layout also leaves room for an Apple Silicon MLX backend beside the OpenMP and CUDA trees.

## Layout

- `repos/kspaceFirstOrder-openmp-linux/` — Linux OpenMP
- `repos/kspaceFirstOrder-openmp-darwin/` — macOS OpenMP (arm64)
- `repos/kspaceFirstOrder-openmp-windows/` — Windows OpenMP
- `repos/kspaceFirstOrder-cuda-linux/` — Linux CUDA (`sm_75` … `sm_120`)
- `repos/kspaceFirstOrder-cuda-windows/` — Windows CUDA (`sm_75` … `sm_120`)
- `scripts/` — vcpkg bootstrap, the Linux static-linkage / glibc check, and the `u_non_staggered` OpenMP smoke test
- `vcpkg-overlays/` — Windows `libaec` overlay used by the vcpkg builds

Canonical build commands are the jobs in [`.github/workflows/ci-multi-platform.yml`](../.github/workflows/ci-multi-platform.yml).

## Linux OpenMP (example)

```bash
sudo apt-get install -y build-essential cmake pkg-config libhdf5-dev libfftw3-dev
cmake -S cpp/repos/kspaceFirstOrder-openmp-linux -B build/openmp-linux \
  -DCMAKE_BUILD_TYPE=Release \
  -DHDF5_ROOT=/usr/lib/x86_64-linux-gnu/hdf5/serial \
  -DCMAKE_PREFIX_PATH="/usr/lib/x86_64-linux-gnu/hdf5/serial;/usr"
cmake --build build/openmp-linux --parallel
./build/openmp-linux/kspaceFirstOrder-OMP --help
```

## License

The C++ solver is GNU LGPL v3. See [`LICENSE.md`](LICENSE.md).
