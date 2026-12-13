use std::{
    env,
    ffi::OsStr,
    path::{Path, PathBuf},
    process::Command,
};

pub const LIBRARIES: &str = include_str!("../native-libraries.txt");

pub fn libraries(build: &Path) -> impl Iterator<Item = &'static str> + '_ {
    LIBRARIES
        .lines()
        .filter(|&name| name != "jaccl" || build.join("jaccl/libjaccl.a").is_file())
}

/// The C compiler that builds the native code, and the developer directory it runs under.
pub struct Compiler {
    pub path: PathBuf,
    /// `None` leaves `DEVELOPER_DIR` and `xcode-select` to choose, as CMake's compiler does.
    pub developer_dir: Option<PathBuf>,
}

impl Compiler {
    /// `/usr/bin/cc` under the inherited `DEVELOPER_DIR` and `xcode-select`: the compiler the
    /// build hands CMake unless `MLX_SYS_SYSTEM_SDK` selects another.
    pub fn usr_bin_cc() -> Self {
        Self {
            path: PathBuf::from("/usr/bin/cc"),
            developer_dir: None,
        }
    }
}

/// Finds the directory holding the `libclang_rt.osx.a` of `compiler`'s toolchain.
///
/// The compiler's own resource directory answers first. Otherwise the newest
/// `lib/clang/<version>` of the developer directory's default toolchain is used, where the
/// developer directory is the compiler's, then `DEVELOPER_DIR`, then `xcode-select`'s.
pub fn find_clang_rt_path(compiler: &Compiler) -> Option<PathBuf> {
    let mut query = Command::new(&compiler.path);
    query.arg("-print-resource-dir");
    if let Some(developer) = &compiler.developer_dir {
        query.env("DEVELOPER_DIR", developer);
    }
    if let Some(resource) = command_output(&mut query) {
        let darwin = Path::new(&resource).join("lib/darwin");
        if darwin.join("libclang_rt.osx.a").is_file() {
            return Some(darwin);
        }
    }

    let developer = match &compiler.developer_dir {
        Some(developer) => developer.clone(),
        None => match env::var_os("DEVELOPER_DIR").filter(|dir| !dir.is_empty()) {
            Some(developer) => PathBuf::from(developer),
            None => PathBuf::from(command_output(
                Command::new("xcode-select").arg("--print-path"),
            )?),
        },
    };
    let clang = developer.join("Toolchains/XcodeDefault.xctoolchain/usr/lib/clang");
    std::fs::read_dir(clang)
        .ok()?
        .flatten()
        .filter_map(|entry| {
            let version = clang_version(&entry.file_name())?;
            let darwin = entry.path().join("lib/darwin");
            darwin
                .join("libclang_rt.osx.a")
                .is_file()
                .then_some((version, darwin))
        })
        .max()
        .map(|(_, darwin)| darwin)
}

/// Parses a `lib/clang` entry such as `21` or `17.0.0` into comparable components.
fn clang_version(name: &OsStr) -> Option<Vec<u64>> {
    name.to_str()?
        .split('.')
        .map(|part| part.parse().ok())
        .collect()
}

fn command_output(command: &mut Command) -> Option<String> {
    let output = command.output().ok()?;
    let text = String::from_utf8(output.stdout).ok()?.trim().to_owned();
    (output.status.success() && !text.is_empty()).then_some(text)
}
