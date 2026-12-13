# mlx-sys

Rust bindings to the mlx-c API. Generated using bindgen.

The crate version is independent of its native source tuple. This revision targets mlx-c
`a341b4925024b88b2c593468f16e12f5e17315da`, whose CMake configuration pins MLX `v0.32.2`.

## Environment variables

Every variable below reruns the build script when it changes. Unset and empty mean the same.

| Variable | Default | Effect |
|---|---|---|
| `MLX_SYS_PREBUILT` | unset: build MLX from source | Absolute path to an installed MLX prefix, or to a Python virtual environment holding the `mlx` wheel ([A prebuilt MLX](#a-prebuilt-mlx)) |
| `MLX_RS_METAL_PATH` | unset | Directory for `mlx.metallib`, used verbatim ([Metal library location](#metal-library-location)) |
| `MLX_SYS_SHARED_METALLIB` | `0` | `1` keeps `mlx.metallib` in the shared `~/.mlx/lib/` cache instead of the build directory |
| `MLX_SYS_BUILD_TYPE` | `Release` | CMake build type of MLX and mlx-c: `Release`, `Debug`, `RelWithDebInfo` or `MinSizeRel`, in any case ([Build type and compiler cache](#build-type-and-compiler-cache)) |
| `MLX_SYS_CCACHE` | `0` | `1` lets MLX compile through `ccache` when it is installed |
| `MLX_SYS_BUILD_DIR` | unset: Cargo's `OUT_DIR` | Absolute path for a CMake tree shared across Cargo target directories ([Native build directory](#native-build-directory)) |
| `MLX_SYS_SYSTEM_SDK` | unset | `1` builds MLX with the system Xcode's SDK and compilers ([macOS SDK and deployment target](#macos-sdk-and-deployment-target)) |
| `MACOSX_DEPLOYMENT_TARGET` | the host's macOS version | Minimum macOS for MLX and its Metal kernels |
| `DEVELOPER_DIR` | `xcode-select`'s choice | Xcode used by `/usr/bin/cc`, and so by the default native build and its clang runtime |

The switches `MLX_SYS_SHARED_METALLIB` and `MLX_SYS_CCACHE` accept `0` or `1`; any other value
stops the build, as does an unknown `MLX_SYS_BUILD_TYPE`. `MLX_SYS_SYSTEM_SDK` is read when the
build script is compiled, so changing it rebuilds the script. The metadata `mlx-sys` publishes
for dependent build scripts is listed under [Build metadata for dependents](#build-metadata-for-dependents).

## Build type and compiler cache

Source builds compile MLX and mlx-c as `Release` by default, whatever the Cargo profile, so a
debug-profile build of a dependent still runs optimized MLX kernels without Metal logging. Set
`MLX_SYS_BUILD_TYPE` to build another CMake type, for example `Debug` to step into MLX:

```sh
MLX_SYS_BUILD_TYPE=Debug cargo build
```

Changing the type reconfigures the same CMake tree and rebuilds MLX. With a prebuilt MLX the
type applies to mlx-c only.

MLX's CMake turns on `ccache` whenever it finds the program, which writes outside Cargo's
directories (`~/Library/Caches/ccache` on macOS). `mlx-sys` turns it off. Set
`MLX_SYS_CCACHE=1` to let MLX use it, for example to share object files between Cargo target
directories.

## macOS SDK and deployment target

Set `MLX_SYS_SYSTEM_SDK=1` to build MLX with the system Xcode selected by
`xcode-select`. The project's devenv shell exports this opt-in on Darwin. Its
compiler, sysroot, SDK queries and Metal compiler apply only to MLX's CMake build
and its dependent native shim; other crates keep their C/C++ build environment.
Devenv also uses Xcode for Rust linking, with system libc++ and without Nix linker
flags. Without the opt-in, the native build keeps its normal CMake configuration,
including in Nix derivations and nix-darwin environments.

Opt-in builds use a separate CMake directory, so entering or leaving devenv does
not reuse a compiler cache from the other mode. Changes to the selected SDK's
`SDKSettings.json` rerun configuration. After switching Xcode with `xcode-select`,
run `cargo clean -p mlx-sys` to select its SDK in opt-in mode.
Changing the deployment target discards the opt-in CMake build tree, including
Metal objects, and rebuilds it.

With `MACOSX_DEPLOYMENT_TARGET` unset, MLX targets the host macOS version. M5
neural-accelerator (NAX) kernels need both a macOS 26.2+ SDK and a 26.2+ deployment
target, with Metal 4 support. A default build on a recent host and Xcode gets these kernels.
On the default path, CMake reads an explicit deployment target at first configure.
Changing it requires `cargo clean -p mlx-sys` or a separate Cargo target directory.
With no explicit target, MLX follows the host version on every configure; after a
macOS upgrade, `cargo clean -p mlx-sys` rebuilds the kernels for the new host.
Set a lower target to support older macOS, at the cost of NAX kernels:

```sh
MACOSX_DEPLOYMENT_TARGET=14.0 cargo build --release
```

The project's devenv shell sets the deployment target to the host macOS version.
Set `MACOSX_DEPLOYMENT_TARGET` after entering the shell if you need an older target.
The SDK selection stays local to MLX; do not export the system `SDKROOT` across devenv.

## Metal library location

Source builds with Metal compile the kernels into `mlx.metallib`. By default it goes to
`metallib/` inside this build's native directory: Cargo's `OUT_DIR`, or the
`MLX_SYS_BUILD_DIR` tree. Builds never write outside Cargo's directories, so concurrent builds
of the same configuration in different target directories cannot race on one file, and
sandboxed builds need no writable home directory. The path is published to dependent build
scripts as `DEP_MLX_METALLIB`.

MLX searches for the library in this order when Metal first initializes
(`load_default_library` in MLX's `backend/metal/device.cpp`):

1. the path set with `mlx_rs::metal::set_metallib_path`, if any;
2. `mlx.metallib` beside the binary that contains MLX: the executable when MLX is linked
   statically, as source builds do, or `libmlx.dylib` with a prebuilt MLX;
3. `Resources/mlx.metallib` beside that binary, then SwiftPM bundle resources;
4. the directory configured at build time, which MLX compiles in.

The compiled-in directory is this build's `OUT_DIR`, so a binary keeps working while its target
directory exists. Binaries that outlive it need one of these:

- **Copy the library next to the binary.** An application's `build.rs` reads
  `DEP_MLX_METALLIB` (it must depend on `mlx-sys` directly), and its packaging copies the file
  next to the executable, or into `Contents/Resources/` of an app bundle, where step 2 or 3
  finds it. This suits shipped applications: the library travels with the binary.
- **`cargo install`.** Cargo builds in a temporary target directory and deletes it after
  installing, so the compiled-in path stops existing. Install with
  `MLX_SYS_SHARED_METALLIB=1`, or with `MLX_RS_METAL_PATH` set to a lasting directory, or copy
  `mlx.metallib` beside the installed binary.
- **Choose at run time.** Call `mlx_rs::metal::set_metallib_path` before the first Metal
  operation.

`MLX_SYS_SHARED_METALLIB=1` restores the shared cache in
`~/.mlx/lib/<mlx-c-key>-<platform>-<deployment-target>-<build-type>-<hash>/`. The hash covers
CMake's platform, resolved deployment target, SDK path and build type. CMake resolves the
directory once after loading its cache and toolchain file, then uses it for compilation and
installation, so different settings have separate directories. `<mlx-c-key>` is the first 12
characters of the pinned mlx-c commit; packaged source without Git metadata uses a
deterministic hash of the mlx-c headers and CMake configuration instead. Builds of the same
configuration in different target directories share and rewrite one file, so they must not run
at the same time. This was the default before; binaries built then keep loading their old
directory.

Set `MLX_RS_METAL_PATH` to use a different directory verbatim as CMake's `MLX_METAL_PATH`.
It takes precedence over both other modes, and the build does not read `HOME`, which supports
sandboxed and Nix builds.

The `metal-jit` feature builds MLX with `MLX_METAL_JIT`: the metallib shrinks from about 136 MB
to 1.5 MB at this pin, and most kernels compile from source the first time they are used.
MLX caches compiled libraries only within a process. The system Metal shader cache can speed
up later runs, but previously unused kernels still compile when first needed.
Results can differ from the precompiled kernels in the last bits.

JIT and non-JIT builds have separate Cargo build directories, and the shared cache appends
`-jit` to `<mlx-c-key>`. `MLX_RS_METAL_PATH` is used as given, without any suffix, so use
separate override directories for different platforms, deployment targets, SDKs, build types
and JIT modes.

## Native build directory

MLX's CMake tree lives in Cargo's `OUT_DIR`, so every Cargo target directory builds MLX again.
Set `MLX_SYS_BUILD_DIR` to an absolute path to keep the tree there instead, in a subdirectory
named after the target, the MLX build type and the `accelerate`, `metal` and `metal-jit`
features, such as `aarch64-apple-darwin/release-accelerate-metal`. Builds with the same target,
build type and features then share one tree, and its `metallib/`, across target directories,
Cargo profiles and toolchains, and the directory can be saved and restored by a CI cache.

Builds that share a tree must not run at the same time, and must agree on `MLX_RS_METAL_PATH`
and `MLX_SYS_SHARED_METALLIB`: MLX compiles the metallib location in, so a different one
rebuilds it. `cargo clean` leaves this directory alone; delete it by hand where this page says
`cargo clean -p mlx-sys`.

## A prebuilt MLX

Building MLX with Metal from source requires Xcode's Metal compiler, including with `metal-jit`.
Command Line Tools alone can build against a prebuilt MLX. Set `MLX_SYS_PREBUILT` to
an absolute path to its prefix. An unset or empty value builds MLX from source.
The prefix contains `include/`, `share/cmake/MLX/`, `lib/libmlx.dylib`,
`lib/libjaccl.dylib` and `lib/mlx.metallib`.

`MLX_SYS_PREBUILT` can also name the root of a Python virtual environment, the directory
holding `pyvenv.cfg`. The build then uses the `mlx` package in its
`lib/python3.*/site-packages/`, choosing the newest Python version that has one. The setting
keeps working when the environment moves to a new Python version, which renames that
directory, and Cargo reruns the build when `pyvenv.cfg` changes:

```toml
# .cargo/config.toml
[env]
MLX_SYS_PREBUILT = "/path/to/venv"
```

Use the MLX version mlx-c pins, named above. A different or unreadable version
stops the build. The `mlx-metal` wheel is a zip archive with this prefix under
`mlx/`. CI uses `mlx_metal-0.32.2-py3-none-macosx_26_0_arm64.whl`.
Its `libmlx.dylib` requires macOS 26.2 or newer, despite the `26_0` tag.
For older macOS, choose the matching `macosx_14_0` or `macosx_15_0` wheel of the
same MLX version and check its library's minimum OS version.
The library must have Metal enabled and JIT disabled. Builds without the `metal`
feature or with `metal-jit` are rejected.

MLX loads `mlx.metallib` from beside `libmlx.dylib`. The wheel determines kernel
availability, including NAX. `MLX_RS_METAL_PATH` and the source build's deployment
target, SDK and profile settings cannot change those kernels.
With `MLX_SYS_SYSTEM_SDK=1`, the selected system SDK and compilers apply only to
mlx-c. Prebuilt and source builds use separate CMake directories.

Binaries must be able to find `@rpath/libmlx.dylib` and its dependency
`@rpath/libjaccl.dylib`. Applications that depend on `mlx-rs` or `mlx-lm` can set
an rpath in `.cargo/config.toml`:

```toml
[target.aarch64-apple-darwin]
rustflags = ["-C", "link-arg=-Wl,-rpath,/absolute/path/to/mlx/lib"]
```

For workspace tests and examples, the same setting can come from `RUSTFLAGS`.
Doctests also need `RUSTDOCFLAGS`, which Cargo does not fill from `RUSTFLAGS`:

```sh
export RUSTFLAGS="-C link-arg=-Wl,-rpath,$MLX_SYS_PREBUILT/lib"
export RUSTDOCFLAGS="$RUSTFLAGS"
```

For local runs without an rpath, set `DYLD_FALLBACK_LIBRARY_PATH` to the prefix's
`lib/` directory. Keep the prefix at the same path and version for as long as its
binaries are used. For distribution, install these runtime files at a stable
location or bundle both dylibs and the metallib together with the application
and use an application-relative rpath, such as `@executable_path/../Frameworks`.

A package can instead take the rpath from `mlx-sys`'s metadata in its own `build.rs`, which
follows `MLX_SYS_PREBUILT` wherever it points. `DEP_MLX_*` reaches only the build scripts of
packages that depend on `mlx-sys` directly, as a normal dependency, so add it next to `mlx-rs`
with the same source:

```toml
[dependencies]
mlx-sys = "0.7"
```

```rust
// build.rs
fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    if let Ok(dir) = std::env::var("DEP_MLX_LIB_DIR") {
        println!("cargo:rustc-link-arg=-Wl,-rpath,{dir}");
    }
}
```

Cargo reruns the script when `mlx-sys`'s build reruns, so a new `MLX_SYS_PREBUILT` relinks
with the new directory.

`cargo:rustc-link-arg` applies to that package's binaries, examples, tests and benchmarks, not
to other packages, so every package whose targets link MLX needs this script: an application
and each library crate with tests that use MLX. In a workspace the packages can share one file
through `build = "../mlx-rpath.rs"`, printing `cargo:rerun-if-changed=../mlx-rpath.rs`. A library's build script cannot add an rpath to its
consumers' binaries, and Cargo does not pass link arguments to doctests, which still need
`RUSTDOCFLAGS` or `[build] rustdocflags`. Source builds link MLX statically and publish no
`DEP_MLX_LIB_DIR`, so the script does nothing there.

Cargo watches the prefix's library, version and CMake files and the wheel's
installation metadata. If a non-wheel prefix is replaced with files whose
timestamps are preserved, run `cargo clean -p mlx-sys` before rebuilding.

## Functions beyond mlx-c

`src/extras` holds C functions that `mlx-sys` adds for MLX state mlx-c v0.7.0 does not expose.
A `CMAKE_PROJECT_mlx.data_INCLUDE` hook (`extras.cmake`) appends them to mlx-c's `mlxc` library,
so they build with mlx-c's compiler, flags and MLX headers and land in `libmlxc` in source and
prebuilt builds alike; bindgen reads `src/extras/mlx_sys_extras.h` with mlx-c's headers. They
follow mlx-c's conventions (return 0 on success; on failure report through mlx-c's error handler
and return 1) and use only MLX's inline accessors and functions `libmlx.dylib` exports, so they
link against the Python wheel too. Their names start with `mlx_sys_`.

| Function | Reports |
|---|---|
| `mlx_sys_array_buffer_info_get` | an array's evaluation status and, once it has memory, its allocator buffer (an `MTL::Buffer*` with Metal), byte offset, data size, allocation size, donatability and the use count of its data |

## Build metadata for dependents

`DEP_MLX_INCLUDE`, `DEP_MLX_DEFINES` and `DEP_MLX_VERSION` are emitted since 0.7.0.
`DEP_MLX_COMPILE_COMMANDS`, `DEP_MLX_METAL`, `DEP_MLX_LIB_DIR`, `DEP_MLX_METALLIB` and
`DEP_MLX_NAX` are unreleased additions after 0.7.0.

`mlx-sys` declares `links = "mlx"`. Cargo passes this metadata to build scripts of
packages that directly depend on `mlx-sys`:

| Variable | Value |
|---|---|
| `DEP_MLX_INCLUDE` | every directory the include path needs, as a path list: the MLX source tree (`mlx/...`), metal-cpp with the `metal` feature, and mlx-c (`mlx/c/...`) |
| `DEP_MLX_DEFINES` | common header definitions, currently `MLX_STATIC` |
| `DEP_MLX_COMPILE_COMMANDS` | CMake compilation database with the native compiler, include paths, definitions, SDK and target flags |
| `DEP_MLX_METAL` | `true` when the native build enables Metal, otherwise `false` |
| `DEP_MLX_VERSION` | the MLX version mlx-c pins, when it can be read |
| `DEP_MLX_LIB_DIR` | with `MLX_SYS_PREBUILT` only: the prefix's `lib/`, which holds `libmlx.dylib`, `libjaccl.dylib` and `mlx.metallib` in the wheel |
| `DEP_MLX_METALLIB` | with the `metal` feature: the absolute path of the `mlx.metallib` binaries load, the source build's or the prefix's |
| `DEP_MLX_NAX` | `true` when the linked MLX has its NAX kernels (see below), otherwise `false` |

With `MLX_SYS_PREBUILT`, `DEP_MLX_INCLUDE` holds the prefix's `include/` (and `include/metal_cpp`
with the `metal` feature) and mlx-c, `DEP_MLX_DEFINES` is empty, since MLX is then a shared library
(no `MLX_STATIC`), and `DEP_MLX_VERSION` is the installed MLX's version. `DEP_MLX_METAL`
is `true`. `DEP_MLX_COMPILE_COMMANDS` is absent: an installed MLX has no compilation database.
Dependents that compile against MLX internals must handle a missing
`DEP_MLX_COMPILE_COMMANDS`. Cargo always sets it in source mode. A shared MLX
exports only its public symbols; backend internals such as `copy_gpu_inplace`
may have headers but no exported symbol. Such extensions need a fallback or
must require a source build.

MLX's build includes its NAX kernels, the matrix-unit kernels of Metal 4 GPUs, only when the
macOS SDK and the deployment target are 26.2 or later and Metal is version 4; otherwise it
defines `MLX_METAL_NO_NAX` for its own sources. Source builds read that from the compilation
database; with `MLX_SYS_PREBUILT`, `mlx-sys` reads the SDK and deployment target recorded in
`libmlx.dylib` (`LC_BUILD_VERSION`). The result is also the `mlx_sys::MLX_HAS_NAX_KERNELS`
constant, which `mlx_rs::metal::is_nax_available` combines with the system and GPU checks MLX
makes at run time.

C++ that extends MLX, such as a custom `mlx::core::Primitive`, must compile against the same
headers `libmlx` was built from. A dependent can use these with the `cc` crate. Passing the
directories with `-isystem` keeps warnings from MLX's own headers out of the dependent's build:

```rust
let mut build = cc::Build::new();
build.cpp(true).std("c++20");
for dir in std::env::split_paths(&std::env::var_os("DEP_MLX_INCLUDE").unwrap()) {
    build.flag("-isystem").flag(dir);
}
for define in std::env::var("DEP_MLX_DEFINES").unwrap().split_whitespace() {
    match define.split_once('=') {
        Some((name, value)) => build.define(name, value),
        None => build.define(define, None),
    };
}
```

In source mode, use the `mlx/array.cpp` entry for the native compiler settings in
`DEP_MLX_COMPILE_COMMANDS`. Keep its compiler and flags, replacing only the source and output
arguments. Add the mlx-c include directory from `DEP_MLX_INCLUDE` when using its private bridge.
Run the compiler in the entry's `directory` to preserve relative arguments. Compilation databases
require a Makefiles or Ninja CMake generator.
