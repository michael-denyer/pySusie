//! Compiles the vendored LAPACK and BLAS Fortran under `fortran/` and the C shim into one static
//! library.
//!
//! The flags are the ones the PR8 eigen gate matched bit for bit against R's `eigen()` on the
//! oracle (`oracle/probes/eigen-gate`, variant V): `-O2 -frecursive`, as reference LAPACK's
//! `make.inc.gfortran` sets them, with `dlamch` at `-O0` as its Makefile compiles it.
//! `-ffp-contract=off` keeps the compiler from fusing a multiply and an add on targets that have
//! the instruction, which is the one optimisation the gate found to change the bits.
//!
//! On macOS arm64 the oracle is CRAN's R, whose `libRlapack.dylib` GNU Fortran 14.2.0 compiled at
//! `-O2 -mcpu=apple-m1` with contraction on (its `DW_AT_producer`). The same flags make the
//! vendored `dpstrf`, `dgesv`, `dpotrf` and `dpotri` bit-identical to it (PR10's `chol-pivot`,
//! `solve` and `potrf` slices, with GNU Fortran 16.2.0). Its LAPACK is 3.12.1, so there the
//! routines under `fortran-macos/` replace their 3.12.0 namesakes.
//!
//! `SUSIE_LAPACK_FC` names the Fortran compiler (default `gfortran`) and `CC` the C compiler
//! (default `cc`).

use std::env;
use std::ffi::{OsStr, OsString};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;

const FLAGS: &[&str] = &["-O2", "-frecursive", "-fPIC", "-ffp-contract=off"];
const FLAGS_NOOPT: &[&str] = &["-O0", "-frecursive", "-fPIC", "-ffp-contract=off"];
/// CRAN's flags for R's LAPACK on macOS arm64, `dlamch` included.
const FLAGS_MACOS_ARM64: &[&str] = &[
    "-O2",
    "-mcpu=apple-m1", // lint-allow(numeric-flags): CRAN's macOS arm64 LAPACK was built for it
    "-fPIC",
    "-mmacosx-version-min=11.0",
    "-ffp-contract=fast", // lint-allow(numeric-flags): the macOS oracle's GNU Fortran contracts
];

/// R 4.5.2's LAPACK 3.12.1 routines that differ from the 3.12.0 tree, and the new ones they call,
/// one file each, as `oracle/macos/extract_lapack.py` writes them.
const OVERLAY_MACOS_ARM64: &str = "fortran-macos/SRC";
/// The Fortran modules, which must be compiled sequentially before the routines that `USE` them.
const MODULES: &[&str] = &["SRC/la_constants.f90", "SRC/la_xisnan.F90"];
const SOURCE_DIRS: &[&str] = &["SRC", "BLAS/SRC", "INSTALL"];

enum Unit {
    Fortran(PathBuf),
    C(PathBuf),
}

impl Unit {
    fn path(&self) -> &Path {
        match self {
            Unit::Fortran(p) | Unit::C(p) => p,
        }
    }
}

fn run(command: &mut Command) {
    let status = command.status().unwrap_or_else(|e| {
        panic!(
            "cannot run {command:?}: {e}. Building susie-lapack needs gfortran 8 or later \
                 (name it with SUSIE_LAPACK_FC) and a C compiler (CC)"
        )
    });
    assert!(status.success(), "{command:?} failed with {status}");
}

fn is_fortran(path: &Path) -> bool {
    let extension = path.extension().and_then(|e| e.to_str());
    path.is_file() && matches!(extension, Some("f" | "F" | "f90" | "F90"))
}

fn object_path(out: &Path, source: &Path) -> PathBuf {
    let stem = source.file_stem().expect("a source file has a name");
    out.join(stem).with_extension("o")
}

fn compile_fortran(fc: &OsStr, out: &Path, macos_arm64: bool, source: &Path) -> PathBuf {
    let object = object_path(out, source);
    let flags = if macos_arm64 {
        FLAGS_MACOS_ARM64
    } else if source.file_name() == Some(OsStr::new("dlamch.f")) {
        FLAGS_NOOPT
    } else {
        FLAGS
    };
    run(Command::new(fc)
        .current_dir(out)
        .args(flags)
        .arg("-c")
        .arg(source)
        .arg("-o")
        .arg(&object));
    object
}

fn compile_c(cc: &OsStr, out: &Path, source: &Path) -> PathBuf {
    let object = object_path(out, source);
    run(Command::new(cc)
        .args(["-O2", "-fPIC", "-c"])
        .arg(source)
        .arg("-o")
        .arg(&object));
    object
}

fn parallel_jobs() -> usize {
    env::var("NUM_JOBS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .filter(|&n| n > 0)
        .or_else(|| thread::available_parallelism().ok().map(usize::from))
        .unwrap_or(1)
}

fn main() {
    let manifest = PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").expect("set by cargo"));
    let out = PathBuf::from(env::var_os("OUT_DIR").expect("set by cargo"));
    let fortran = manifest.join("fortran");
    let fc: OsString = env::var_os("SUSIE_LAPACK_FC").unwrap_or_else(|| "gfortran".into());
    let cc: OsString = env::var_os("CC").unwrap_or_else(|| "cc".into());
    println!("cargo:rerun-if-env-changed=SUSIE_LAPACK_FC");
    println!("cargo:rerun-if-env-changed=CC");
    println!("cargo:rerun-if-changed=fortran");
    println!("cargo:rerun-if-changed=fortran-macos");
    println!("cargo:rerun-if-changed=shim");

    let macos_arm64 = env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("macos")
        && env::var("CARGO_CFG_TARGET_ARCH").as_deref() == Ok("aarch64");
    let mut module_sources: Vec<PathBuf> = MODULES.iter().map(|m| fortran.join(m)).collect();
    let mut routine_sources: Vec<PathBuf> = Vec::new();
    for dir in SOURCE_DIRS {
        let mut files: Vec<PathBuf> = fs::read_dir(fortran.join(dir))
            .unwrap_or_else(|e| panic!("cannot list fortran/{dir}: {e}"))
            .map(|entry| entry.expect("a readable directory entry").path())
            .filter(|path| is_fortran(path) && !module_sources.contains(path))
            .collect();
        files.sort();
        routine_sources.extend(files);
    }
    if macos_arm64 {
        let overlay = manifest.join(OVERLAY_MACOS_ARM64);
        let mut files: Vec<PathBuf> = fs::read_dir(&overlay)
            .unwrap_or_else(|e| panic!("cannot list {OVERLAY_MACOS_ARM64}: {e}"))
            .map(|entry| entry.expect("a readable directory entry").path())
            .filter(|path| is_fortran(path))
            .collect();
        files.sort();
        // Keep overlaid module files in `module_sources` so their `.mod` files still build first.
        for file in files {
            if let Some(slot) = module_sources
                .iter_mut()
                .find(|m| m.file_stem() == file.file_stem())
            {
                *slot = file;
            } else {
                routine_sources.retain(|s| s.file_stem() != file.file_stem());
                routine_sources.push(file);
            }
        }
    }

    // 1. Compile `.mod`-producing Fortran modules sequentially in dependency order.
    let mut objects: Vec<PathBuf> = module_sources
        .iter()
        .map(|source| compile_fortran(&fc, &out, macos_arm64, source))
        .collect();

    // 2. Compile the independent Fortran routines and C shim in parallel, preserving deterministic
    //    object order for `ar crs`.
    let mut units: Vec<Unit> = routine_sources.into_iter().map(Unit::Fortran).collect();
    units.push(Unit::C(manifest.join("shim/runtime.c")));
    let next = AtomicUsize::new(0);
    let workers = parallel_jobs().min(units.len()).max(1);
    thread::scope(|scope| {
        for _ in 0..workers {
            scope.spawn(|| {
                loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    let Some(unit) = units.get(i) else {
                        break;
                    };
                    match unit {
                        Unit::Fortran(source) => {
                            compile_fortran(&fc, &out, macos_arm64, source);
                        }
                        Unit::C(source) => {
                            compile_c(&cc, &out, source);
                        }
                    }
                }
            });
        }
    });
    objects.extend(units.iter().map(|u| object_path(&out, u.path())));

    let archive = out.join("libsusie_lapack_f.a");
    // `ar` appends to an archive that exists, so a rebuild starts from none.
    let _ = fs::remove_file(&archive);
    run(Command::new("ar").arg("crs").arg(&archive).args(&objects));
    println!("cargo:rustc-link-search=native={}", out.display());
    println!("cargo:rustc-link-lib=static=susie_lapack_f");
}
