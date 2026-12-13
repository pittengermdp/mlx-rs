# CHANGELOG

## Unreleased

- Compile C functions from `src/extras` into `libmlxc` next to mlx-c's, starting with
  `mlx_sys_array_buffer_info_get`, which reports where an evaluated array's data lives

- Source builds write `mlx.metallib` to `metallib/` in the build's own native directory
  (`OUT_DIR`, or the `MLX_SYS_BUILD_DIR` tree) instead of the shared `~/.mlx/lib/`, so
  concurrent builds of one configuration no longer race on a file, sandboxed builds need no
  writable home, and binaries no longer compile in a path under `~/.mlx`. `MLX_SYS_SHARED_METALLIB=1`
  restores the shared cache, `MLX_RS_METAL_PATH` still overrides both, and binaries that
  outlive their target directory (`cargo install`, shipped apps) need one of the options in the
  README. The file's path is published as `DEP_MLX_METALLIB`, for source and prebuilt builds

- Build MLX and mlx-c as `Release` regardless of the Cargo profile; dev-profile source builds
  used to compile MLX as `Debug`, with Metal kernel logging. `MLX_SYS_BUILD_TYPE` selects
  `Debug`, `RelWithDebInfo` or `MinSizeRel` instead, and names the `MLX_SYS_BUILD_DIR` subtree

- Turn MLX's `ccache` use off (`MLX_USE_CCACHE=OFF`), which wrote outside Cargo's directories
  whenever `ccache` was installed; `MLX_SYS_CCACHE=1` turns it back on

- Rerun the native build when mlx-c's `CMakeLists.txt` (the MLX pin) or anything under
  `mlx/c/` changes, including its `.cpp` sources and private headers, in source and prebuilt
  builds; source builds used to track only the public headers

- Link the clang runtime of the compiler that built MLX, found through its
  `-print-resource-dir` or else the newest `lib/clang/<version>` of the toolchain, honouring
  `DEVELOPER_DIR`; the directory used to depend on `read_dir` order

- `MLX_SYS_PREBUILT` accepts a Python virtual environment's root and uses the `mlx` package in
  its newest `lib/python3.*/site-packages/`, so the setting survives a Python upgrade

- Generate the bindings for Rust 1.88, the workspace MSRV, instead of 1.73: `extern` blocks
  become `unsafe extern`, as edition 2024 requires, and the layout tests become compile-time
  assertions. Function and type declarations are unchanged

- `MLX_HAS_NAX_KERNELS` and `DEP_MLX_NAX` say whether the linked MLX has its NAX kernels, read
  from the compilation database in source builds and from `libmlx.dylib`'s build version with
  `MLX_SYS_PREBUILT`

## 0.8.0

- Update the pinned native tuple to mlx-c `a26f2d58` (v0.8.0) and MLX `0.32.4`.
  Distributed rank/size functions become status-returning getters, and
  `mlx_gather_qmm` gains an optional global-scale array.

- Build against an installed MLX with `MLX_SYS_PREBUILT`, set to its prefix: mlx-c is built
  against that MLX and linked to its `libmlx.dylib`, so a machine without Xcode's Metal compiler
  can build. The prefix's `lib/` is published as `DEP_MLX_LIB_DIR`, for dependents' rpath

- `MLX_SYS_BUILD_DIR` keeps MLX's CMake tree outside Cargo's `OUT_DIR`, so separate target
  directories and CI caches can share one native build

- Publish the native compilation database and Metal feature state as
  `DEP_MLX_COMPILE_COMMANDS` and `DEP_MLX_METAL`, so dependent build scripts can
  match MLX's compiler, SDK and target flags

- Generate the bindings with bindgen 0.73; the system opaque types `_malloc_zone_t`
  and `__sFILEX` no longer derive `Copy` and `Clone`

- `MLX_SYS_SYSTEM_SDK=1` builds MLX with the system Xcode's SDK, compilers and Metal
  compiler in a separate CMake build directory, for environments such as Nix whose
  SDK would otherwise turn off the M5 neural-accelerator kernels (#450)

- Keep metallibs in `~/.mlx/lib/` per platform, deployment target, SDK and build
  profile, so builds that differ in any of these no longer overwrite each other's
  kernels; binaries built earlier keep loading the old directory (#450)

## 0.7.0

- Update the pinned native tuple to mlx-c `a341b49` (v0.7.0); MLX stays at `0.32.2`.
  The C API adds 19 stream functions, and the `mlx_io_vtable_` callbacks change
  return types: `seek` returns `int`, `read` and `write` return `size_t`
- Declare `links = "mlx"` and publish the MLX include path (MLX, metal-cpp and
  mlx-c), the MLX defines and the pinned MLX version as `DEP_MLX_*`, so
  dependent build scripts can compile C++ against the exact MLX this crate built
  (#390, thanks @SneakyBerry)
- Add the `metal-jit` feature, which builds MLX with `MLX_METAL_JIT` and keeps its
  metallib in `~/.mlx/lib/<mlx-c key>-jit/` (#391, thanks @anuejn)
- Link the `libjaccl` archive MLX builds, so `mlx_distributed_*` links on macOS SDK
  26.2 and later
- The generated bindings no longer declare `malloc` and `realloc`, which Rust 1.99
  rejects

## 0.6.0

- Update the pinned native tuple to mlx-c `c74db530` and MLX `0.32.2`
- Link the vendored `gguflib` archive; the GGUF symbols were unusable before
- Write the Metal library to `~/.mlx/lib/<mlx-c key>/` so binaries from
  `cargo install` can find it; `MLX_RS_METAL_PATH` overrides the location

## 0.1.2-release

- Update generated bindings to mlx-c 0.1.2

## ~~0.1.2~~

- ~~Update generated bindings to mlx-c 0.1.2~~
- Mistakenly published 0.1.0 as 0.1.2

## 0.1.0

- Update generated bindings to mlx-c 0.1.0
