// SPDX-License-Identifier: GPL-2.0-only
//! NVIDIA diagnostics and optional local CUDA F32 memory/cuBLAS GEMM adapter.
use std::{env, ffi::OsStr, fmt, fs, io::Read, path::Path, process::Command};

#[cfg(feature = "cuda-adapter")]
mod cuda_adapter;
#[cfg(feature = "cuda-adapter")]
pub use cuda_adapter::{CudaBuffer, CudaSession};
mod gemm;
pub use gemm::GemmShape;
mod cuda_decoder;
mod decoder_graph;
mod decoder_kv_graph;
mod embedding_norm;
mod structural;
pub use cuda_decoder::{
    validate_step_inputs, CudaDecoderConfig, CudaDecoderError, CudaDecoderExecutor,
    CudaDecoderKvCache, CudaDecoderLayerWeights, CudaDecoderWeights, CudaProfile, CudaProfileLevel,
};
pub use decoder_graph::{
    DecoderGraphError, DecoderGraphPayload, DecoderGraphRequest, DecoderGraphShape,
    DecoderStructuralGraph,
};
pub use decoder_kv_graph::{
    DecoderKvGraphPayload, DecoderKvGraphRequest, DecoderKvGraphShape, DecoderKvStructuralGraph,
};
pub use embedding_norm::{
    EmbeddingNormError, EmbeddingNormPayload, EmbeddingNormRequest, EmbeddingNormShape,
};
pub use structural::StructuralGraph;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum NvidiaError {
    MissingDriver,
    MissingToolkit,
    MissingLibrary(&'static str),
    InvalidMetadata,
    UnsupportedToolkit(String),
    UnsupportedCompute(String),
    IncompatibleDriver(String),
    ExecutionAdapterUnavailable,
    InvalidDeviceOrdinal(u32),
    ExecutionFeatureDisabled,
    DependencyApprovalPending,
    InvalidGemmDimensions,
    InvalidBufferLength,
    InvalidMemoryLimit,
    SizeOverflow,
    ForeignBuffer,
    MemoryLimitExceeded {
        required: usize,
        limit: usize,
    },
    Driver {
        operation: &'static str,
        detail: String,
    },
    Blas {
        operation: &'static str,
        detail: String,
    },
    LibraryLoadFailure,
}
impl fmt::Display for NvidiaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}
impl std::error::Error for NvidiaError {}
#[derive(Clone, Debug)]
pub struct ProbeData {
    pub device_csv: Option<String>,
    pub toolkit_version: Option<String>,
    pub driver_library: bool,
    pub runtime_library: bool,
    pub blas_library: bool,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NvidiaDevice {
    pub ordinal: u32,
    pub name: String,
    pub driver: String,
    pub compute: String,
    pub memory_mib: u64,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NvidiaEnvironment {
    pub devices: Vec<NvidiaDevice>,
    pub toolkit_version: String,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SupportStatus {
    CandidateUntested,
}
fn output(program: &str, args: &[&str]) -> Option<String> {
    let result = Command::new(program).args(args).output().ok()?;
    if !result.status.success() {
        return None;
    }
    String::from_utf8(result.stdout).ok()
}
fn parse_toolkit_version(toolkit: &str) -> Option<(u32, u32)> {
    let (major, minor) = toolkit.split_once('.')?;
    if major.is_empty()
        || minor.is_empty()
        || !major.bytes().all(|b| b.is_ascii_digit())
        || !minor.bytes().all(|b| b.is_ascii_digit())
    {
        return None;
    }
    Some((major.parse().ok()?, minor.parse().ok()?))
}
fn parse_driver_major(driver: &str) -> Option<u32> {
    let mut parts = driver.split('.');
    let major = parts.next()?;
    if major.is_empty() || !major.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    for part in parts {
        if part.is_empty() || !part.bytes().all(|b| b.is_ascii_digit()) {
            return None;
        }
    }
    major.parse().ok()
}
fn min_driver_major(toolkit_major: u32, toolkit_minor: u32) -> u32 {
    match (toolkit_major, toolkit_minor) {
        (12, 0..=4) => 550,
        (12, 5) => 555,
        (12, 6..=7) => 560,
        (12, 8) => 570,
        (12, 9) => 575,
        _ => 580,
    }
}
fn host_elf_machine() -> Option<u16> {
    #[cfg(target_arch = "x86_64")]
    {
        Some(62) // EM_X86_64
    }
    #[cfg(target_arch = "aarch64")]
    {
        Some(183) // EM_AARCH64
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        None
    }
}
fn is_host_shared_library(path: &Path) -> bool {
    let Some(expected_machine) = host_elf_machine() else {
        return false;
    };
    let Ok(mut file) = fs::File::open(path) else {
        return false;
    };
    let Ok(meta) = file.metadata() else {
        return false;
    };
    if !meta.is_file() {
        return false;
    }
    let mut header = [0u8; 20];
    if file.read_exact(&mut header).is_err() {
        return false;
    }
    let expected_endian = if cfg!(target_endian = "little") {
        1u8
    } else {
        2u8
    };
    if header[0..4] != *b"\x7fELF" || header[4] != 2 || header[5] != expected_endian {
        return false;
    }
    let read_u16 = |bytes: [u8; 2]| {
        if cfg!(target_endian = "little") {
            u16::from_le_bytes(bytes)
        } else {
            u16::from_be_bytes(bytes)
        }
    };
    let e_type = read_u16([header[16], header[17]]);
    let e_machine = read_u16([header[18], header[19]]);
    e_type == 3 && e_machine == expected_machine
}
fn matches_soname(file_name: &str, base: &str) -> bool {
    if file_name == base {
        return true;
    }
    let Some(suffix) = file_name
        .strip_prefix(base)
        .and_then(|s| s.strip_prefix('.'))
    else {
        return false;
    };
    !suffix.is_empty()
        && suffix
            .split('.')
            .all(|part| !part.is_empty() && part.bytes().all(|b| b.is_ascii_digit()))
}
fn ldconfig_matching_paths<'a>(ldconfig_cache: &'a str, soname: &str) -> Vec<&'a str> {
    ldconfig_cache
        .lines()
        .filter_map(|line| {
            let (left, right) = line.split_once(" => ")?;
            let path = right.trim();
            if path.is_empty() {
                return None;
            }
            let name = left.split_whitespace().next()?;
            matches_soname(name, soname).then_some(path)
        })
        .collect()
}
fn ldconfig_has_library(ldconfig_cache: &str, soname: &str) -> bool {
    ldconfig_matching_paths(ldconfig_cache, soname)
        .into_iter()
        .any(|path| is_host_shared_library(Path::new(path)))
}
fn ld_library_path_has_library(ld_library_path: Option<&OsStr>, soname: &str) -> bool {
    let Some(paths) = ld_library_path else {
        return false;
    };
    for dir in env::split_paths(paths) {
        if dir.as_os_str().is_empty() || !dir.is_absolute() {
            continue;
        }
        let Ok(entries) = fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let file_name = entry.file_name();
            let Some(name) = file_name.to_str() else {
                continue;
            };
            if matches_soname(name, soname) && is_host_shared_library(&entry.path()) {
                return true;
            }
        }
    }
    false
}
fn library_available(ldconfig_cache: &str, ld_library_path: Option<&OsStr>, soname: &str) -> bool {
    ldconfig_has_library(ldconfig_cache, soname)
        || ld_library_path_has_library(ld_library_path, soname)
}
impl NvidiaEnvironment {
    pub fn from_probe(p: ProbeData) -> Result<Self, NvidiaError> {
        let csv = p.device_csv.ok_or(NvidiaError::MissingDriver)?;
        for (available, name) in [
            (p.driver_library, "libcuda.so"),
            (p.runtime_library, "libcudart.so"),
            (p.blas_library, "libcublasLt.so"),
        ] {
            if !available {
                return Err(NvidiaError::MissingLibrary(name));
            }
        }
        let toolkit = p.toolkit_version.ok_or(NvidiaError::MissingToolkit)?;
        // Deliberately narrow candidate envelope (CUDA 12.0..12.9 and
        // 13.0..13.9), not a tested support promise.
        let (toolkit_major, toolkit_minor) = parse_toolkit_version(&toolkit)
            .filter(|&(major, minor)| matches!(major, 12 | 13) && minor <= 9)
            .ok_or_else(|| NvidiaError::UnsupportedToolkit(toolkit.clone()))?;
        let min_driver = min_driver_major(toolkit_major, toolkit_minor);
        let mut devices = Vec::new();
        for line in csv.lines().filter(|s| !s.trim().is_empty()) {
            let fields: Vec<_> = line.split(',').map(str::trim).collect();
            if fields.len() != 5 {
                return Err(NvidiaError::InvalidMetadata);
            }
            let ordinal = fields[0]
                .parse()
                .map_err(|_| NvidiaError::InvalidMetadata)?;
            if fields[1].is_empty() || devices.iter().any(|d: &NvidiaDevice| d.ordinal == ordinal) {
                return Err(NvidiaError::InvalidMetadata);
            }
            let driver = parse_driver_major(fields[2]).ok_or(NvidiaError::InvalidMetadata)?;
            // Per-toolkit minimum driver floor (R550 for CUDA 12.0..12.4,
            // R555 for 12.5, R560 for 12.6..12.7, R570 for 12.8, R575 for 12.9,
            // R580 for CUDA 13.0..13.9).
            if driver < min_driver {
                return Err(NvidiaError::IncompatibleDriver(fields[2].into()));
            }
            let (major, minor) = fields[3]
                .split_once('.')
                .ok_or(NvidiaError::InvalidMetadata)?;
            let capability = (
                major
                    .parse::<u32>()
                    .map_err(|_| NvidiaError::InvalidMetadata)?,
                minor
                    .parse::<u32>()
                    .map_err(|_| NvidiaError::InvalidMetadata)?,
            );
            if capability < (7, 5) {
                return Err(NvidiaError::UnsupportedCompute(fields[3].into()));
            }
            let memory_mib = fields[4]
                .parse()
                .map_err(|_| NvidiaError::InvalidMetadata)?;
            if memory_mib == 0 {
                return Err(NvidiaError::InvalidMetadata);
            }
            devices.push(NvidiaDevice {
                ordinal,
                name: fields[1].into(),
                driver: fields[2].into(),
                compute: fields[3].into(),
                memory_mib,
            });
        }
        if devices.is_empty() {
            return Err(NvidiaError::MissingDriver);
        }
        Ok(Self {
            devices,
            toolkit_version: toolkit,
        })
    }
    pub fn detect() -> Result<Self, NvidiaError> {
        let csv = output(
            "nvidia-smi",
            &[
                "--query-gpu=index,name,driver_version,compute_cap,memory.total",
                "--format=csv,noheader,nounits",
            ],
        );
        if csv.is_none() {
            return Err(NvidiaError::MissingDriver);
        }
        let nvcc = output("nvcc", &["--version"]);
        let toolkit = nvcc
            .as_deref()
            .and_then(|s| s.split("release ").nth(1))
            .and_then(|s| s.split(',').next())
            .map(|s| s.trim().to_owned());
        let libraries = output("ldconfig", &["-p"])
            .or_else(|| output("/sbin/ldconfig", &["-p"]))
            .or_else(|| output("/usr/sbin/ldconfig", &["-p"]))
            .unwrap_or_default();
        let ld_library_path = env::var_os("LD_LIBRARY_PATH");
        Self::from_probe(ProbeData {
            device_csv: csv,
            toolkit_version: toolkit,
            driver_library: library_available(&libraries, ld_library_path.as_deref(), "libcuda.so"),
            runtime_library: library_available(
                &libraries,
                ld_library_path.as_deref(),
                "libcudart.so",
            ),
            blas_library: library_available(
                &libraries,
                ld_library_path.as_deref(),
                "libcublasLt.so",
            ),
        })
    }
    pub fn support_status(&self) -> SupportStatus {
        SupportStatus::CandidateUntested
    }
    pub fn require_execution(&self) -> Result<(), NvidiaError> {
        Err(NvidiaError::ExecutionAdapterUnavailable)
    }

    /// Checks the requested preflight ordinal, then reports the execution blocker.
    /// This never opens a CUDA context or establishes runtime compatibility.
    /// Preflight ordinals must be remapped against CUDA enumeration by a future
    /// adapter, including CUDA_VISIBLE_DEVICES handling.
    pub fn require_execution_on(&self, ordinal: u32) -> Result<(), NvidiaError> {
        if !self.devices.iter().any(|device| device.ordinal == ordinal) {
            return Err(NvidiaError::InvalidDeviceOrdinal(ordinal));
        }
        #[cfg(feature = "cuda-adapter")]
        {
            // Full decoder execution is still unavailable; use CudaSession
            // explicitly for the narrower local memory/GEMM operations.
            Err(NvidiaError::ExecutionAdapterUnavailable)
        }
        #[cfg(not(feature = "cuda-adapter"))]
        {
            Err(NvidiaError::ExecutionFeatureDisabled)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{
        host_elf_machine, is_host_shared_library, ld_library_path_has_library,
        ldconfig_has_library, ldconfig_matching_paths, library_available, matches_soname,
        parse_driver_major, parse_toolkit_version,
    };
    use std::{
        env,
        ffi::OsString,
        fs,
        path::PathBuf,
        time::{SystemTime, UNIX_EPOCH},
    };

    fn fake_elf(e_type: u16, e_machine: u16) -> [u8; 64] {
        let mut buf = [0u8; 64];
        buf[0..4].copy_from_slice(b"\x7fELF");
        buf[4] = 2; // ELFCLASS64
        buf[5] = if cfg!(target_endian = "little") { 1 } else { 2 };
        let type_bytes = if cfg!(target_endian = "little") {
            e_type.to_le_bytes()
        } else {
            e_type.to_be_bytes()
        };
        let mach_bytes = if cfg!(target_endian = "little") {
            e_machine.to_le_bytes()
        } else {
            e_machine.to_be_bytes()
        };
        buf[16..18].copy_from_slice(&type_bytes);
        buf[18..20].copy_from_slice(&mach_bytes);
        buf
    }

    fn host_elf_so() -> [u8; 64] {
        fake_elf(3, host_elf_machine().expect("supported host arch"))
    }

    struct TempDir(PathBuf);
    impl TempDir {
        fn new(tag: &str) -> Self {
            let nanos = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .expect("clock before unix epoch")
                .as_nanos();
            let path = env::temp_dir().join(format!(
                "backend-nvidia-{tag}-{}-{nanos}",
                std::process::id()
            ));
            fs::create_dir_all(&path).expect("create temp test dir");
            Self(path)
        }
    }
    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn toolkit_version_parser_requires_strict_major_minor_digits() {
        assert_eq!(parse_toolkit_version("12.0"), Some((12, 0)));
        assert_eq!(parse_toolkit_version("13.0"), Some((13, 0)));
        assert_eq!(parse_toolkit_version("12.+4"), None);
        assert_eq!(parse_toolkit_version("+12.4"), None);
        assert_eq!(parse_toolkit_version("13.0.1"), None);
        assert_eq!(parse_toolkit_version("13."), None);
        assert_eq!(parse_toolkit_version(".0"), None);
    }

    #[test]
    fn driver_parser_rejects_non_numeric_or_empty_components() {
        assert_eq!(parse_driver_major("580.82.07"), Some(580));
        assert_eq!(parse_driver_major("550"), Some(550));
        assert_eq!(parse_driver_major("580.beta"), None);
        assert_eq!(parse_driver_major("580."), None);
        assert_eq!(parse_driver_major(".82"), None);
        assert_eq!(parse_driver_major("+580.82"), None);
    }

    #[test]
    fn soname_matching_accepts_exact_and_numeric_versions_only() {
        assert!(matches_soname("libcuda.so", "libcuda.so"));
        assert!(matches_soname("libcuda.so.1", "libcuda.so"));
        assert!(matches_soname("libcuda.so.580.82.07", "libcuda.so"));
        assert!(matches_soname("libcudart.so.13", "libcudart.so"));
        assert!(matches_soname("libcublasLt.so.12.8.4.1", "libcublasLt.so"));
        assert!(!matches_soname("libcudadebugger.so.1", "libcuda.so"));
        assert!(!matches_soname("libcuda.so.bak", "libcuda.so"));
        assert!(!matches_soname("libcuda.so.", "libcuda.so"));
        assert!(!matches_soname("libcuda.so..1", "libcuda.so"));
        assert!(!matches_soname("libcuda.so.1a", "libcuda.so"));
    }

    #[test]
    fn elf_check_requires_host_64bit_shared_object() {
        let dir = TempDir::new("elf");
        let valid = dir.0.join("valid.so");
        let text = dir.0.join("text.so");
        let exec = dir.0.join("exec.so");
        let wrong_arch = dir.0.join("wrong_arch.so");
        let other_machine = if host_elf_machine() == Some(62) {
            183
        } else {
            62
        };
        fs::write(&valid, host_elf_so()).unwrap();
        fs::write(&text, b"not an elf file at all").unwrap();
        fs::write(&exec, fake_elf(2, host_elf_machine().unwrap())).unwrap();
        fs::write(&wrong_arch, fake_elf(3, other_machine)).unwrap();

        assert!(is_host_shared_library(&valid));
        assert!(!is_host_shared_library(&text));
        assert!(!is_host_shared_library(&exec));
        assert!(!is_host_shared_library(&wrong_arch));
        assert!(!is_host_shared_library(&dir.0));
    }

    #[test]
    fn ldconfig_parser_matches_cache_entries_and_verifies_host_elf() {
        let dir = TempDir::new("ldconfig");
        let rt = dir.0.join("libcudart.so.13");
        let blas = dir.0.join("libcublasLt.so.13");
        let fake_cuda = dir.0.join("libcuda.so.1");
        fs::write(&rt, host_elf_so()).unwrap();
        fs::write(&blas, host_elf_so()).unwrap();
        fs::write(&fake_cuda, b"not-elf").unwrap();

        let cache = format!(
            "5 libs found in cache `/etc/ld.so.cache'\n\
             \tlibcudadebugger.so.1 (libc6,x86-64) => {}/libcudadebugger.so.1\n\
             \tlibcudart.so.13 (libc6,x86-64) => {}\n\
             \tlibcublasLt.so.13 (libc6,x86-64) => {}\n\
             \tlibcuda.so.1 (libc6,x86-64) => {}\n\
             \tlibother.so.1 (libc6,x86-64) => /opt/libcuda.so/libother.so.1\n",
            dir.0.display(),
            rt.display(),
            blas.display(),
            fake_cuda.display(),
        );
        assert_eq!(
            ldconfig_matching_paths(&cache, "libcuda.so"),
            vec![fake_cuda.to_str().unwrap()]
        );
        assert!(!ldconfig_has_library(&cache, "libcuda.so"));
        assert!(ldconfig_has_library(&cache, "libcudart.so"));
        assert!(ldconfig_has_library(&cache, "libcublasLt.so"));
    }

    #[test]
    fn ld_library_path_requires_absolute_dirs_and_host_elf_files() {
        let dir = TempDir::new("ldpath");
        let noise_dir = TempDir::new("ldpath-noise");
        let missing = dir.0.join("does-not-exist");

        // Directory with only non-matching names, non-ELF stubs, directories, and dangling symlinks.
        fs::write(noise_dir.0.join("libcuda.so.bak"), host_elf_so()).unwrap();
        fs::write(noise_dir.0.join("libcudadebugger.so.1"), host_elf_so()).unwrap();
        fs::write(noise_dir.0.join("libcuda.so.1"), b"plain-text-not-elf").unwrap();
        fs::create_dir(noise_dir.0.join("libcublasLt.so")).unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::symlink;
            symlink(
                noise_dir.0.join("missing-target"),
                noise_dir.0.join("libcudart.so.13"),
            )
            .unwrap();
        }
        assert!(!ld_library_path_has_library(
            Some(noise_dir.0.as_os_str()),
            "libcuda.so"
        ));
        assert!(!ld_library_path_has_library(
            Some(noise_dir.0.as_os_str()),
            "libcudart.so"
        ));
        assert!(!ld_library_path_has_library(
            Some(noise_dir.0.as_os_str()),
            "libcublasLt.so"
        ));

        // Directory with a valid symlink to a host ELF shared object and a regular host ELF file.
        let backing = dir.0.join("driver_target.bin");
        fs::write(&backing, host_elf_so()).unwrap();
        fs::write(dir.0.join("libcublasLt.so.13"), host_elf_so()).unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::symlink;
            symlink(&backing, dir.0.join("libcuda.so.1")).unwrap();
        }
        #[cfg(not(unix))]
        {
            fs::write(dir.0.join("libcuda.so.1"), host_elf_so()).unwrap();
        }

        // Relative paths must be ignored even if they resolve to existing directories.
        assert!(!ld_library_path_has_library(
            Some(&OsString::from(".")),
            "libcuda.so"
        ));

        let joined = env::join_paths([
            PathBuf::new(),
            PathBuf::from("relative/path"),
            missing,
            noise_dir.0.clone(),
            dir.0.clone(),
        ])
        .unwrap();
        assert!(ld_library_path_has_library(Some(&joined), "libcuda.so"));
        assert!(ld_library_path_has_library(Some(&joined), "libcublasLt.so"));
        assert!(!ld_library_path_has_library(Some(&joined), "libcudart.so"));

        let rt = dir.0.join("libcudart.so.13");
        fs::write(&rt, host_elf_so()).unwrap();
        let cache = format!("\tlibcudart.so.13 (libc6,x86-64) => {}\n", rt.display());
        assert!(library_available(&cache, Some(&joined), "libcuda.so"));
        assert!(library_available(&cache, Some(&joined), "libcudart.so"));
        assert!(library_available(&cache, Some(&joined), "libcublasLt.so"));
        assert!(!ld_library_path_has_library(
            Some(&OsString::from("")),
            "libcuda.so"
        ));
    }
}
