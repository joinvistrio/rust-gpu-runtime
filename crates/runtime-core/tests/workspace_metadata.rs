use std::fs;
use std::path::PathBuf;

fn workspace_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(|path| path.parent())
        .expect("runtime-core must be inside the workspace")
        .to_path_buf()
}

fn read_workspace_file(path: &str) -> String {
    fs::read_to_string(workspace_root().join(path))
        .unwrap_or_else(|error| panic!("could not read {path}: {error}"))
}

#[test]
fn workspace_declares_the_core_crate() {
    let manifest = read_workspace_file("Cargo.toml");

    assert!(manifest.contains("[workspace]"));
    assert!(manifest.contains("crates/runtime-core"));
    assert!(!manifest.contains("[package]"), "workspace must be virtual");
}

#[test]
fn license_contains_the_full_gpl_v2_text() {
    let license = read_workspace_file("LICENSE");
    let core_manifest = read_workspace_file("crates/runtime-core/Cargo.toml");

    assert!(core_manifest.contains("license = \"GPL-2.0-only\""));
    assert!(read_workspace_file("README.md").contains("GPL-2.0-only"));

    for required_text in [
        "GNU GENERAL PUBLIC LICENSE",
        "Version 2, June 1991",
        "Everyone is permitted to copy and distribute verbatim copies",
        "END OF TERMS AND CONDITIONS",
    ] {
        assert!(
            license.contains(required_text),
            "GPL-2.0-only license is missing {required_text:?}"
        );
    }
}

#[test]
fn support_matrix_distinguishes_support_statuses_and_names_smoke_target() {
    let matrix = read_workspace_file("docs/support-matrix.md").to_lowercase();

    for required_text in ["planned", "tested", "supported", "t4", "smoke"] {
        assert!(
            matrix.contains(required_text),
            "support matrix is missing {required_text:?}"
        );
    }
    assert!(
        matrix.contains("universal") || matrix.contains("not all"),
        "support matrix must not imply universal NVIDIA support"
    );
}

#[test]
fn benchmark_methodology_requires_hardware_and_baseline_fields() {
    let methodology = read_workspace_file("docs/benchmark-methodology.md").to_lowercase();

    for required_text in ["hardware", "baseline"] {
        assert!(
            methodology.contains(required_text),
            "benchmark methodology is missing the {required_text} field"
        );
    }
}
