//! Compiles every `kernels/*.cu` file into one sm_121a fatbin and refuses to
//! produce a crate whose fatbin lacks sm_121a SASS.
//!
//! Environment:
//! - `CUDA_HOME` (default `/usr/local/cuda`): toolkit holding `bin/nvcc` and `bin/cuobjdump`.
//! - `DGX_KERNELS_GENCODE` (default `arch=compute_121a,code=sm_121a`): the
//!   `-gencode` value. Only for testing the SASS check; any value without
//!   sm_121a SASS fails the build.
//! - `DGX_KERNELS_DEFINES` (default unset: none): build options for the kernels
//!   that read one through `#ifndef`, as `NAME=VALUE` separated by spaces or
//!   commas, each passed to nvcc as `-DNAME=VALUE`. Only the names in
//!   [`DEFINES`] are accepted. Unset, the nvcc command is the same as without it.
//!   Every other kernel constant is fixed at build time; SETTINGS.md (repository root)
//!   lists them with the reason.
//! - `DGX_MODEL` (required, no default): `qwen38` or `qwen4`, the column of `kernels/shapes.def`
//!   the kernels compile with, passed to nvcc as `-DDGX_MODEL=<n>`. One build serves one model.

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

const DEFAULT_GENCODE: &str = "arch=compute_121a,code=sm_121a";
const REQUIRED_SASS: &str = "sm_121a";

/// The kernel build options `DGX_KERNELS_DEFINES` may set: (name, the file whose `#ifndef` reads it, its value
/// there when unset).
const DEFINES: [(&str, &str, &str); 3] = [
    ("MOE_EXPERT_STAGES", "kernels/moe.cu", "3"),
    ("MOE_EXPERT_REGS", "kernels/moe.cu", "224"),
    ("MOE_PF_PREFETCH", "kernels/moe_prefill.cu", "6"),
];

/// The nvcc `-D` options of a `DGX_KERNELS_DEFINES` value.
///
/// # Panics
/// On an item that is not `NAME=VALUE` with a name from [`DEFINES`] and a non-negative integer value.
fn define_args(v: &str) -> Vec<String> {
    v.split([' ', '\t', ','])
        .filter(|d| !d.is_empty())
        .map(|d| {
            let (name, value) = d.split_once('=').unwrap_or_else(|| panic!("DGX_KERNELS_DEFINES: {d:?} needs NAME=VALUE"));
            let known: Vec<&str> = DEFINES.iter().map(|(n, _, _)| *n).collect();
            assert!(known.contains(&name), "DGX_KERNELS_DEFINES: {name} is not a kernel build option; the kernels read only {known:?}");
            assert!(value.parse::<u32>().is_ok(), "DGX_KERNELS_DEFINES: {name}={value:?} is not a non-negative integer");
            format!("-D{name}={value}")
        })
        .collect()
}

fn main() {
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let kernel_dir = manifest_dir.join("../../kernels").canonicalize().unwrap();
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let cuda_home = PathBuf::from(env::var("CUDA_HOME").unwrap_or_else(|_| "/usr/local/cuda".into()));
    // The toolkit's cuobjdump, for tests that read the fatbin's resource usage (dgx_kernels::CUOBJDUMP).
    println!("cargo:rustc-env=DGX_KERNELS_CUOBJDUMP={}", cuda_home.join("bin/cuobjdump").display());
    let gencode = env::var("DGX_KERNELS_GENCODE").unwrap_or_else(|_| DEFAULT_GENCODE.into());
    let defines = define_args(&env::var("DGX_KERNELS_DEFINES").unwrap_or_default());
    if !defines.is_empty() {
        println!("cargo:warning=DGX_KERNELS_DEFINES: nvcc {}", defines.join(" "));
    }

    let model = model_define();
    println!("cargo:rerun-if-env-changed=DGX_MODEL");
    println!("cargo:rerun-if-changed={}", kernel_dir.join("shapes.def").display());
    println!("cargo:rerun-if-env-changed=CUDA_HOME");
    println!("cargo:rerun-if-env-changed=DGX_KERNELS_GENCODE");
    println!("cargo:rerun-if-env-changed=DGX_KERNELS_DEFINES");
    println!("cargo:rerun-if-changed={}", kernel_dir.display());

    let mut sources: Vec<PathBuf> = fs::read_dir(&kernel_dir)
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().is_some_and(|x| x == "cu" || x == "cuh"))
        .collect();
    sources.sort();
    for s in &sources {
        println!("cargo:rerun-if-changed={}", s.display());
    }

    // One translation unit, so one module holds every kernel and nvcc needs
    // no device link step.
    //
    // Path-independent output: nvcc records the input file's name in the fatbin and, with
    // -lineinfo, each source directory in the line tables. Absolute paths there
    // would name the build machine's user and make the binary depend on where
    // the tree and the target live. So nvcc runs in OUT_DIR on relative names
    // only: the unity file `dgx_kernels.cu`, and the sources through the
    // symlink `OUT_DIR/kernels` (the preprocessor keeps the name it was given;
    // it does not resolve symlinks).
    let link = out_dir.join("kernels");
    match fs::symlink_metadata(&link) {
        Ok(m) if m.file_type().is_symlink() => fs::remove_file(&link).unwrap(),
        Ok(_) => panic!("{} exists and is not a symlink", link.display()),
        Err(_) => {}
    }
    std::os::unix::fs::symlink(&kernel_dir, &link).unwrap();
    let body: String = sources
        .iter()
        .filter(|p| p.extension().unwrap() == "cu")
        .map(|p| format!("#include \"kernels/{}\"\n", p.file_name().unwrap().to_str().unwrap()))
        .collect();
    fs::write(out_dir.join("dgx_kernels.cu"), body).unwrap();

    // No line tables: -lineinfo puts nvcc's working directory, an absolute path, in
    // the line tables, and nvcc 13.0 has no prefix map for device code. So a
    // release build has no line tables; the SASS is the same with or without
    // them. DGX_KERNELS_LINEINFO=1 adds them back for profiling (Nsight source
    // view), at the cost of a binary that names its build directory.
    println!("cargo:rerun-if-env-changed=DGX_KERNELS_LINEINFO");
    let lineinfo = env::var("DGX_KERNELS_LINEINFO").is_ok_and(|v| v == "1");
    if lineinfo {
        println!("cargo:warning=DGX_KERNELS_LINEINFO=1: the kernels carry line tables naming {}", out_dir.display());
    }
    let fatbin = out_dir.join("dgx_kernels.fatbin");
    let nvcc = cuda_home.join("bin/nvcc");
    run(Command::new(&nvcc)
        .current_dir(&out_dir)
        .arg("-fatbin")
        .arg(format!("-gencode={gencode}"))
        .args(["-O3", "-std=c++17", "-Xptxas=-warn-spills"])
        .args(lineinfo.then_some("-lineinfo"))
        .arg(&model)
        .args(&defines)
        .args(["-I", "kernels", "-o", "dgx_kernels.fatbin", "dgx_kernels.cu"]));

    check_sass(&cuda_home.join("bin/cuobjdump"), &fatbin);
}

/// The nvcc `-DDGX_MODEL=<n>` option for `DGX_MODEL`, numbered as in `kernels/shapes.cuh`.
///
/// When `DGX_MODEL` is unset or names no known model, the build fails with one line on stderr (exit 1, no panic):
/// a build never picks a model by default.
fn model_define() -> String {
    let v = env::var("DGX_MODEL").unwrap_or_default();
    let n = match v.as_str() {
        "qwen38" => 1,
        "qwen4" => 2,
        _ => {
            let got = if v.is_empty() { "DGX_MODEL is not set".to_string() } else { format!("DGX_MODEL={v:?} is not a model dgxer builds") };
            eprintln!("{got}: build with DGX_MODEL=qwen38 or DGX_MODEL=qwen4");
            std::process::exit(1);
        }
    };
    format!("-DDGX_MODEL={n}")
}

fn run(cmd: &mut Command) -> String {
    let out = cmd.output().unwrap_or_else(|e| panic!("cannot run {cmd:?}: {e}"));
    let stderr = String::from_utf8_lossy(&out.stderr);
    if !out.status.success() {
        panic!("{cmd:?} failed with {}:\n{stderr}", out.status);
    }
    for line in stderr.lines() {
        println!("cargo:warning={line}");
    }
    String::from_utf8_lossy(&out.stdout).into_owned()
}

fn check_sass(cuobjdump: &Path, fatbin: &Path) {
    let listing = run(Command::new(cuobjdump).arg("--list-elf").arg(fatbin));
    let has_sass = listing
        .lines()
        .any(|l| l.starts_with("ELF file") && l.trim_end().ends_with(&format!(".{REQUIRED_SASS}.cubin")));
    if !has_sass {
        panic!(
            "{} contains no {REQUIRED_SASS} SASS; `cuobjdump --list-elf` printed:\n{listing}",
            fatbin.display()
        );
    }
}
