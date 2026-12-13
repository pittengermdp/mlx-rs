extern crate cmake;

use cmake::Config;
use std::{
    env, fs,
    path::{Path, PathBuf},
    process::Command,
};

#[path = "src/bindgen_config.rs"]
mod bindgen_config;

#[path = "src/native_link.rs"]
mod native_link;

#[cfg(feature = "metal")]
fn mlx_c_key(mlx_c_root: &Path) -> String {
    if mlx_c_root.join(".git").exists() {
        let output = Command::new("git")
            .arg("-C")
            .arg(mlx_c_root)
            .args(["rev-parse", "HEAD"])
            .output();
        if let Ok(output) = output {
            if output.status.success() {
                let commit = String::from_utf8_lossy(&output.stdout);
                let commit = commit.trim();
                if commit.len() >= 12 && commit.bytes().all(|byte| byte.is_ascii_hexdigit()) {
                    return commit[..12].to_owned();
                }
            }
        }
    }

    let mut files = bindgen_config::discover_headers(mlx_c_root)
        .expect("Unable to discover mlx-c headers for the metallib key");
    files.push(mlx_c_root.join("CMakeLists.txt"));
    files.sort();

    let mut hash = 0xcbf29ce484222325_u64;
    for file in files {
        let relative = file.strip_prefix(mlx_c_root).unwrap_or(&file);
        for byte in relative.to_string_lossy().bytes().chain([0]) {
            hash ^= u64::from(byte);
            hash = hash.wrapping_mul(0x100000001b3);
        }
        for byte in fs::read(&file).expect("Unable to hash mlx-c source for the metallib key") {
            hash ^= u64::from(byte);
            hash = hash.wrapping_mul(0x100000001b3);
        }
    }
    format!("{hash:016x}")[..12].to_owned()
}

/// Reads a `0`/`1` switch, treating unset or empty as off and rejecting anything else.
fn env_flag(name: &str) -> bool {
    println!("cargo:rerun-if-env-changed={name}");
    match env::var_os(name) {
        None => false,
        Some(value) => match value.to_str() {
            Some("" | "0") => false,
            Some("1") => true,
            _ => panic!("{name} must be 0 or 1: {}", value.to_string_lossy()),
        },
    }
}

/// The CMake build type for MLX and mlx-c: `MLX_SYS_BUILD_TYPE`, or Release.
///
/// The build script's own profile does not decide it, so dev-profile builds still get an
/// optimized MLX.
fn build_type() -> &'static str {
    const BUILD_TYPES: [&str; 4] = ["Release", "Debug", "RelWithDebInfo", "MinSizeRel"];
    println!("cargo:rerun-if-env-changed=MLX_SYS_BUILD_TYPE");
    let Some(value) = env::var_os("MLX_SYS_BUILD_TYPE").filter(|value| !value.is_empty()) else {
        return BUILD_TYPES[0];
    };
    value
        .to_str()
        .and_then(|value| {
            BUILD_TYPES
                .into_iter()
                .find(|build_type| build_type.eq_ignore_ascii_case(value))
        })
        .unwrap_or_else(|| {
            panic!(
                "MLX_SYS_BUILD_TYPE must be one of {}: {}",
                BUILD_TYPES.join(", "),
                value.to_string_lossy()
            )
        })
}

/// Selects the directory MLX writes `mlx.metallib` to and compiles in as its fallback path.
///
/// `MLX_RS_METAL_PATH` is used verbatim. `MLX_SYS_SHARED_METALLIB=1` keeps the shared
/// `~/.mlx/lib/<key>-…` cache. Otherwise the library stays inside this build's native tree,
/// so concurrent and sandboxed builds never write outside Cargo's directories.
#[cfg(feature = "metal")]
fn configure_metallib(config: &mut Config, mlx_c_root: &Path, native_out: &Path) {
    let hook = Path::new("metallib.cmake")
        .canonicalize()
        .expect("Unable to locate the metallib configuration");
    config.define("CMAKE_PROJECT_mlx_INCLUDE", hook);
    if let Some(path) = env::var_os("MLX_RS_METAL_PATH").filter(|path| !path.is_empty()) {
        config.define("MLX_RS_METAL_BASE", "");
        config.define("MLX_METAL_PATH", path);
        return;
    }
    if !env_flag("MLX_SYS_SHARED_METALLIB") {
        config.define("MLX_RS_METAL_BASE", "");
        config.define("MLX_METAL_PATH", native_out.join("metallib"));
        return;
    }

    let home = env::var_os("HOME").expect("HOME must be set for MLX_SYS_SHARED_METALLIB");
    // A JIT metallib cannot supply the kernels needed by a non-JIT build.
    let key = if cfg!(feature = "metal-jit") {
        format!("{}-jit", mlx_c_key(mlx_c_root))
    } else {
        mlx_c_key(mlx_c_root)
    };
    config.define(
        "MLX_RS_METAL_BASE",
        PathBuf::from(home).join(".mlx").join("lib").join(key),
    );
}

fn system_sdk_enabled() -> bool {
    // Cargo tracks option_env! without adding rerun directives to the default build.
    option_env!("MLX_SYS_SYSTEM_SDK") == Some("1")
        && env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("macos")
}

fn native_out_dir(prebuilt: bool) -> PathBuf {
    let mut out = match env::var_os("MLX_SYS_BUILD_DIR").filter(|dir| !dir.is_empty()) {
        Some(dir) => {
            assert!(
                Path::new(&dir).is_absolute(),
                "MLX_SYS_BUILD_DIR must be an absolute path: {}",
                Path::new(&dir).display()
            );
            // Keyed by MLX's build type rather than Cargo's profile, which no longer selects it.
            let mut name = vec![build_type().to_ascii_lowercase()];
            name.extend(cfg!(feature = "accelerate").then(|| "accelerate".to_owned()));
            name.extend(cfg!(feature = "metal").then(|| "metal".to_owned()));
            name.extend(cfg!(feature = "metal-jit").then(|| "jit".to_owned()));
            PathBuf::from(dir)
                .join(env::var("TARGET").unwrap())
                .join(name.join("-"))
        }
        None => PathBuf::from(env::var_os("OUT_DIR").unwrap()),
    };
    if prebuilt {
        out = out.join("prebuilt");
    }
    if system_sdk_enabled() {
        out.join("system-sdk")
    } else {
        out
    }
}

fn cache_value<'a>(cache: &'a str, key: &str) -> Option<&'a str> {
    cache.lines().find_map(|line| {
        let (name, entry) = line.split_once(':')?;
        let (_, value) = entry.split_once('=')?;
        (name == key).then_some(value)
    })
}

fn host_macos_version() -> String {
    xcode_path(
        Command::new("/usr/bin/sw_vers").arg("-productVersion"),
        "cannot determine the host macOS version",
    )
    .expect("Unable to select the macOS deployment target")
}

fn deployment_target() -> String {
    env::var("MACOSX_DEPLOYMENT_TARGET")
        .ok()
        .filter(|target| !target.is_empty())
        .unwrap_or_else(host_macos_version)
}

fn xcode_path(command: &mut Command, missing: &str) -> Result<String, String> {
    let output = command.output().map_err(|_| missing.to_owned())?;
    let path = String::from_utf8_lossy(&output.stdout).trim().to_owned();
    if !output.status.success() || path.is_empty() {
        return Err(missing.to_owned());
    }
    Ok(path)
}

fn configure_macos(config: &mut Config, prebuilt: bool) -> Result<native_link::Compiler, String> {
    println!("cargo:rerun-if-env-changed=MACOSX_DEPLOYMENT_TARGET");
    let developer = xcode_path(
        Command::new("/usr/bin/xcode-select")
            .arg("-p")
            .env_remove("DEVELOPER_DIR"),
        "system Xcode developer directory is missing; select an Xcode installation with xcode-select",
    )?;
    let query = |args: &[&str], missing: &str| {
        xcode_path(
            Command::new("/usr/bin/xcrun")
                .args(["--sdk", "macosx"])
                .args(args)
                .env("DEVELOPER_DIR", &developer)
                .env_remove("SDKROOT"),
            missing,
        )
    };
    let sdk = query(
        &["--show-sdk-path"],
        "macOS SDK is missing from system Xcode",
    )?;
    let cc = query(&["--find", "clang"], "clang is missing from system Xcode")?;
    let cxx = query(
        &["--find", "clang++"],
        "clang++ is missing from system Xcode",
    )?;
    #[cfg(feature = "metal")]
    if !prebuilt {
        query(
            &["metal", "--version"],
            "Metal compiler is missing; select a full Xcode installation with the Metal toolchain",
        )?;
    }
    let mut paths = vec![PathBuf::from("/usr/bin")];
    paths.extend(env::split_paths(&env::var_os("PATH").unwrap_or_default()));
    config.env("PATH", env::join_paths(paths).map_err(|e| e.to_string())?);
    config.env("DEVELOPER_DIR", &developer);
    config.env("SDKROOT", &sdk);
    if Path::new(&sdk).join("SDKSettings.json").is_file() {
        println!("cargo:rerun-if-changed={sdk}/SDKSettings.json");
    }
    let out = native_out_dir(prebuilt);
    let build = out.join("build");
    let target = deployment_target();
    if let Ok(cache) = fs::read_to_string(build.join("CMakeCache.txt")) {
        if [
            ("CMAKE_C_COMPILER", &cc),
            ("CMAKE_CXX_COMPILER", &cxx),
            ("CMAKE_OSX_SYSROOT", &sdk),
            ("CMAKE_OSX_DEPLOYMENT_TARGET", &target),
        ]
        .iter()
        .any(|(key, value)| cache_value(&cache, key) != Some(value.as_str()))
        {
            // CMake drops -D options on compiler changes; Metal AIR rules ignore target changes.
            fs::remove_dir_all(&build)
                .map_err(|e| format!("cannot reset {}: {e}", build.display()))?;
        }
    }
    config.define("CMAKE_OSX_SYSROOT", &sdk);
    // Dependents replay compile_commands.json outside CMake's environment.
    config.define("CMAKE_C_COMPILER", &cc);
    config.define("CMAKE_CXX_COMPILER", &cxx);
    config.define("CMAKE_OSX_DEPLOYMENT_TARGET", target);

    // CMake owns the SDK and deployment target; cc's defaults come from Nix.
    config.no_default_flags(true);
    let mut c = cc::Build::new();
    c.compiler(&cc);
    let mut cpp = cc::Build::new();
    cpp.compiler(cxx);
    config.init_c_cfg(c).init_cxx_cfg(cpp);
    Ok(native_link::Compiler {
        path: PathBuf::from(cc),
        developer_dir: Some(PathBuf::from(developer)),
    })
}

fn build_and_link_mlx_c() {
    println!("cargo:rerun-if-env-changed=MLX_SYS_PREBUILT");
    let prebuilt = env::var_os("MLX_SYS_PREBUILT").filter(|value| !value.is_empty());
    if let Some(prefix) = &prebuilt {
        assert!(
            Path::new(prefix).is_absolute(),
            "MLX_SYS_PREBUILT must be an absolute path: {}",
            Path::new(prefix).display()
        );
    }
    if prebuilt.is_some() && !cfg!(feature = "metal") {
        panic!("MLX_SYS_PREBUILT requires the metal feature; the prebuilt MLX has Metal enabled");
    }
    if prebuilt.is_some() && cfg!(feature = "metal-jit") {
        panic!(
            "MLX_SYS_PREBUILT does not support metal-jit; the prebuilt MLX uses compiled kernels"
        );
    }
    let mlx_c_root = Path::new("src/mlx-c");
    let native_out = native_out_dir(prebuilt.is_some());
    let mut config = Config::new(mlx_c_root);
    config.very_verbose(true);
    config.out_dir(&native_out);
    config.define("CMAKE_INSTALL_PREFIX", ".");
    config.define("CMAKE_EXPORT_COMPILE_COMMANDS", "ON");

    // Use Xcode's clang to ensure compatibility with the macOS SDK
    config.define("CMAKE_C_COMPILER", "/usr/bin/cc");
    config.define("CMAKE_CXX_COMPILER", "/usr/bin/c++");
    // The /usr/bin shim follows DEVELOPER_DIR and xcode-select, as CMake's compiler does.
    let mut compiler = native_link::Compiler::usr_bin_cc();
    if system_sdk_enabled() {
        match configure_macos(&mut config, prebuilt.is_some()) {
            Ok(system) => compiler = system,
            Err(error) => {
                eprintln!("mlx-sys: cannot configure the system SDK: {error}");
                std::process::exit(1);
            }
        }
    }

    config.profile(build_type());
    // src/extras: functions mlx-sys adds next to mlx-c's own, compiled into libmlxc.
    let extras = Path::new("extras.cmake")
        .canonicalize()
        .expect("Unable to locate the extras hook");
    config.define("CMAKE_PROJECT_mlx.data_INCLUDE", extras);

    if let Some(prefix) = prebuilt {
        let prefix = resolve_prebuilt_prefix(Path::new(&prefix));
        link_prebuilt_mlx(config, &prefix, mlx_c_root, &compiler);
        return;
    }

    config.define("MLX_BUILD_METAL", "OFF");
    config.define("MLX_BUILD_ACCELERATE", "OFF");
    // MLX turns ccache on whenever it is installed, writing outside Cargo's directories.
    config.define(
        "MLX_USE_CCACHE",
        if env_flag("MLX_SYS_CCACHE") {
            "ON"
        } else {
            "OFF"
        },
    );

    #[cfg(feature = "metal")]
    {
        config.define("MLX_BUILD_METAL", "ON");
        #[cfg(feature = "metal-jit")]
        config.define("MLX_METAL_JIT", "ON");
        configure_metallib(&mut config, mlx_c_root, &native_out);
    }

    #[cfg(feature = "accelerate")]
    {
        config.define("MLX_BUILD_ACCELERATE", "ON");
    }

    // build the mlx-c project
    let dst = config.build();

    publish_native_sources(&dst, mlx_c_root);
    // MLX leaves its NAX kernels out, and defines MLX_METAL_NO_NAX for its own sources, when the
    // SDK, deployment target or Metal version is too old for them.
    let compile_commands = fs::read_to_string(dst.join("build/compile_commands.json"))
        .expect("Unable to read compile_commands.json");
    publish_nax(cfg!(feature = "metal") && !compile_commands.contains("MLX_METAL_NO_NAX"));

    println!("cargo:rustc-link-search=native={}/build/lib", dst.display());
    // mlx's GGUF io depends on the vendored gguflib archive, which cmake leaves
    // in the mlx build tree instead of installing next to libmlx.
    println!(
        "cargo:rustc-link-search=native={}/build/_deps/mlx-build/mlx/io",
        dst.display()
    );
    for library in native_link::libraries(&dst.join("build")) {
        if library == "jaccl" {
            println!(
                "cargo:rustc-link-search=native={}/build/jaccl",
                dst.display()
            );
        }
        println!("cargo:rustc-link-lib=static={library}");
    }

    println!("cargo:rustc-link-lib=c++");
    println!("cargo:rustc-link-lib=dylib=objc");
    println!("cargo:rustc-link-lib=framework=Foundation");

    #[cfg(feature = "metal")]
    {
        println!("cargo:rustc-link-lib=framework=Metal");
        let directory = fs::read_to_string(dst.join("build/mlx-metal-path.txt"))
            .expect("Unable to read the configured metallib directory");
        let metallib = Path::new(&directory).join("mlx.metallib");
        if !metallib.exists() {
            println!(
                "cargo:warning=mlx.metallib was not created at {}; Metal operations may fail at runtime",
                metallib.display()
            );
        }
        println!("cargo::metadata=metallib={}", metallib.display());
    }

    #[cfg(feature = "accelerate")]
    {
        println!("cargo:rustc-link-lib=framework=Accelerate");
    }

    // Link against Xcode's clang runtime for ___isPlatformVersionAtLeast symbol
    // This is needed on macOS 26+ where the bundled LLVM runtime may be outdated
    // See: https://github.com/conda-forge/llvmdev-feedstock/issues/244
    link_clang_rt(&compiler);
}

/// Links the clang runtime of the compiler that built the native code, when it has one.
fn link_clang_rt(compiler: &native_link::Compiler) {
    if let Some(clang_rt_path) = native_link::find_clang_rt_path(compiler) {
        println!("cargo:rustc-link-search={}", clang_rt_path.display());
        println!("cargo:rustc-link-lib=static=clang_rt.osx");
    }
}

/// Dependents read this metadata as `DEP_MLX_*`; the README documents the contract.
fn publish_native_sources(dst: &Path, mlx_c_root: &Path) {
    let deps = dst.join("build").join("_deps");
    let manifest = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let include = [
        Some(deps.join("mlx-src")),
        cfg!(feature = "metal").then(|| deps.join("metal_cpp-src")),
        Some(manifest.join(mlx_c_root)),
    ];
    let include = env::join_paths(include.into_iter().flatten())
        .expect("MLX include directories must not contain the path-list separator");
    println!("cargo::metadata=include={}", include.display());
    println!("cargo::metadata=defines=MLX_STATIC");
    println!(
        "cargo::metadata=compile_commands={}",
        dst.join("build/compile_commands.json").display()
    );
    println!("cargo::metadata=metal={}", cfg!(feature = "metal"));
    if let Some(version) = pinned_mlx_version(mlx_c_root) {
        println!("cargo::metadata=version={version}");
    }
}

/// Tells mlx-sys (`cfg(mlx_nax)`, behind `MLX_HAS_NAX_KERNELS`) and dependents (`DEP_MLX_NAX`)
/// whether the linked MLX has its NAX kernels.
fn publish_nax(nax: bool) {
    if nax {
        println!("cargo::rustc-cfg=mlx_nax");
    }
    println!("cargo::metadata=nax={nax}");
}

/// Whether a prebuilt libmlx has MLX's NAX kernels. MLX builds them only when the macOS SDK
/// and the deployment target are both 26.2 or later (and Metal is version 4, which that SDK
/// has), and the library's `LC_BUILD_VERSION` records both.
fn prebuilt_has_nax(dylib: &Path) -> bool {
    const MACOS_26_2: u32 = (26 << 16) | (2 << 8);
    match macho_build_version(dylib) {
        Some((minos, sdk)) => minos >= MACOS_26_2 && sdk >= MACOS_26_2,
        None => {
            println!(
                "cargo:warning=cannot read the build version of {}; assuming it has no NAX kernels",
                dylib.display()
            );
            false
        }
    }
}

/// Reads `(minos, sdk)` from the `LC_BUILD_VERSION` command of a thin 64-bit Mach-O file.
fn macho_build_version(path: &Path) -> Option<(u32, u32)> {
    use std::io::Read;

    const MH_MAGIC_64: u32 = 0xfeed_facf;
    const LC_BUILD_VERSION: u32 = 0x32;
    const HEADER_SIZE: usize = 32;
    let mut header = Vec::new();
    fs::File::open(path)
        .ok()?
        .take(64 * 1024)
        .read_to_end(&mut header)
        .ok()?;
    let word = |offset: usize| -> Option<u32> {
        let bytes = header.get(offset..offset.checked_add(4)?)?;
        Some(u32::from_le_bytes(bytes.try_into().ok()?))
    };
    if word(0)? != MH_MAGIC_64 {
        return None;
    }
    let mut offset = HEADER_SIZE;
    for _ in 0..word(16)? {
        let (command, size) = (word(offset)?, word(offset + 4)?);
        if command == LC_BUILD_VERSION {
            return Some((word(offset + 12)?, word(offset + 16)?));
        }
        offset = offset.checked_add(usize::try_from(size).ok()?)?;
    }
    None
}

fn pinned_mlx_version(mlx_c_root: &Path) -> Option<String> {
    let cmake = fs::read_to_string(mlx_c_root.join("CMakeLists.txt")).ok()?;
    cmake.lines().find_map(|line| {
        let tag = line.trim().strip_prefix("GIT_TAG v")?;
        tag.split(|c: char| c == ')' || c.is_whitespace())
            .next()
            .map(str::to_owned)
    })
}

fn link_prebuilt_mlx(
    mut config: Config,
    prefix: &Path,
    mlx_c_root: &Path,
    compiler: &native_link::Compiler,
) {
    let resolved = prefix.canonicalize().unwrap_or_else(|error| {
        panic!(
            "MLX_SYS_PREBUILT: cannot resolve {}: {error}",
            prefix.display()
        )
    });
    let lib_dir = prefix.join("lib");
    for file in ["libmlx.dylib", "mlx.metallib"] {
        assert!(
            lib_dir.join(file).is_file(),
            "MLX_SYS_PREBUILT: no {file} in {}",
            lib_dir.display()
        );
    }
    let cmake_dir = prefix.join("share").join("cmake").join("MLX");
    let version = prebuilt_version(&cmake_dir)
        .expect("MLX_SYS_PREBUILT: cannot read the MLX version from MLXConfigVersion.cmake");
    let pinned = pinned_mlx_version(mlx_c_root)
        .expect("MLX_SYS_PREBUILT: cannot read the MLX version pinned by mlx-c");
    assert_eq!(
        version, pinned,
        "MLX_SYS_PREBUILT holds MLX {version}, but mlx-c requires MLX {pinned}"
    );
    for file in [
        "lib/libmlx.dylib",
        "lib/libjaccl.dylib",
        "lib/mlx.metallib",
        "include/mlx/version.h",
        "share/cmake/MLX/MLXConfig.cmake",
        "share/cmake/MLX/MLXConfigVersion.cmake",
        "share/cmake/MLX/MLXTargets.cmake",
        "share/cmake/MLX/MLXTargets-release.cmake",
    ] {
        let path = prefix.join(file);
        if path.is_file() {
            println!("cargo:rerun-if-changed={}", path.display());
        }
    }
    // Wheel upgrades remove the old metadata even when library mtimes are preserved.
    let metadata = prefix
        .join("..")
        .join(format!("mlx_metal-{version}.dist-info"));
    for file in ["METADATA", "RECORD"] {
        let path = metadata.join(file);
        if path.is_file() {
            println!("cargo:rerun-if-changed={}", path.display());
        }
    }
    let prefix = resolved;
    let lib_dir = prefix.join("lib");
    let cmake_dir = prefix.join("share/cmake/MLX");
    config.define("MLX_C_USE_SYSTEM_MLX", "ON");
    config.define("MLX_DIR", &cmake_dir);
    let dst = config.build();

    let manifest = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let include = [
        Some(prefix.join("include")),
        cfg!(feature = "metal").then(|| prefix.join("include").join("metal_cpp")),
        Some(manifest.join(mlx_c_root)),
    ];
    let include = env::join_paths(include.into_iter().flatten())
        .expect("MLX include directories must not contain the path-list separator");
    println!("cargo::metadata=include={}", include.display());
    println!("cargo::metadata=defines=");
    println!("cargo::metadata=metal=true");
    println!("cargo::metadata=version={version}");
    // Dependents must add their own rpath for the wheel's @rpath/libmlx.dylib.
    println!("cargo::metadata=lib_dir={}", lib_dir.display());
    publish_nax(prebuilt_has_nax(&lib_dir.join("libmlx.dylib")));
    println!(
        "cargo::metadata=metallib={}",
        lib_dir.join("mlx.metallib").display()
    );

    println!("cargo:rustc-link-search=native={}/build/lib", dst.display());
    println!("cargo:rustc-link-search=native={}", lib_dir.display());
    println!("cargo:rustc-link-lib=static=mlxc");
    println!("cargo:rustc-link-lib=dylib=mlx");
    println!("cargo:rustc-link-lib=c++");
    println!("cargo:rustc-link-lib=dylib=objc");
    println!("cargo:rustc-link-lib=framework=Foundation");
    link_clang_rt(compiler);
}

/// Returns the MLX prefix `MLX_SYS_PREBUILT` names.
///
/// A Python virtual environment's root (the directory holding `pyvenv.cfg`) stands for the
/// `mlx` package in its `lib/python3.*/site-packages`, so the setting survives a Python upgrade
/// that renames that directory. With several Python versions installed, the newest one with an
/// `mlx` package wins.
fn resolve_prebuilt_prefix(prefix: &Path) -> PathBuf {
    let config = prefix.join("pyvenv.cfg");
    if !config.is_file() {
        return prefix.to_owned();
    }
    // A recreated or upgraded environment rewrites pyvenv.cfg.
    println!("cargo:rerun-if-changed={}", config.display());
    let lib = prefix.join("lib");
    let entries = fs::read_dir(&lib)
        .unwrap_or_else(|error| panic!("MLX_SYS_PREBUILT: cannot list {}: {error}", lib.display()));
    let mut packages: Vec<(Vec<u64>, PathBuf)> = entries
        .flatten()
        .filter_map(|entry| {
            let name = entry.file_name().into_string().ok()?;
            let version = name
                .strip_prefix("python")?
                .split('.')
                .map(str::parse)
                .collect::<Result<Vec<u64>, _>>()
                .ok()?;
            let package = entry.path().join("site-packages").join("mlx");
            package
                .join("lib")
                .join("libmlx.dylib")
                .is_file()
                .then_some((version, package))
        })
        .collect();
    packages.sort();
    match packages.pop() {
        Some((_, package)) => package,
        None => panic!(
            "MLX_SYS_PREBUILT: the virtual environment {} has no lib/python3.*/site-packages/mlx \
             with lib/libmlx.dylib",
            prefix.display()
        ),
    }
}

fn prebuilt_version(cmake_dir: &Path) -> Option<String> {
    let text = fs::read_to_string(cmake_dir.join("MLXConfigVersion.cmake")).ok()?;
    text.lines().find_map(|line| {
        let rest = line.trim().strip_prefix("set(PACKAGE_VERSION \"")?;
        rest.split('"').next().map(str::to_owned)
    })
}

fn main() {
    println!("cargo::rustc-check-cfg=cfg(mlx_nax)");
    println!("cargo:rerun-if-env-changed=MLX_RS_METAL_PATH");
    println!("cargo:rerun-if-env-changed=MLX_SYS_BUILD_DIR");
    println!("cargo:rerun-if-env-changed=MLX_SYS_SHARED_METALLIB");
    println!("cargo:rerun-if-env-changed=MLX_SYS_CCACHE");
    // Selects the compiler behind /usr/bin/cc and the clang runtime linked with it.
    println!("cargo:rerun-if-env-changed=DEVELOPER_DIR");
    println!("cargo:rerun-if-changed=native-libraries.txt");
    println!("cargo:rerun-if-changed=metallib.cmake");
    println!("cargo:rerun-if-changed=metal-worker-encoders.patch");
    println!("cargo:rerun-if-changed=src/native_link.rs");
    println!("cargo:rerun-if-changed=src/bindgen_config.rs");
    println!("cargo:rerun-if-changed=extras.cmake");
    println!("cargo:rerun-if-changed=src/extras");
    let mlx_c_root = PathBuf::from("src/mlx-c");
    // Both build modes compile mlx-c: its CMakeLists.txt pins MLX, and Cargo scans the
    // mlx/c directory recursively, covering the sources, private headers and added files.
    println!(
        "cargo:rerun-if-changed={}",
        mlx_c_root.join("CMakeLists.txt").display()
    );
    println!(
        "cargo:rerun-if-changed={}",
        mlx_c_root.join("mlx").join("c").display()
    );
    build_and_link_mlx_c();

    let headers =
        bindgen_config::discover_headers(&mlx_c_root).expect("Unable to discover headers");
    for header in &headers {
        let relative =
            bindgen_config::relative_header(&mlx_c_root, header).expect("Unable to record header");
        println!(
            "cargo:rerun-if-changed={}",
            mlx_c_root.join(relative).display()
        );
    }
    let bindings = bindgen_config::builder(&mlx_c_root, &headers)
        .header("src/extras/mlx_sys_extras.h")
        .parse_callbacks(Box::new(bindgen::CargoCallbacks::new()))
        .generate()
        .expect("Unable to generate bindings");

    // Write the bindings to the $OUT_DIR/bindings.rs file.
    let out_path = PathBuf::from(env::var("OUT_DIR").unwrap());
    bindings
        .write_to_file(out_path.join("bindings.rs"))
        .expect("Couldn't write bindings!");
}
