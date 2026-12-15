// SPDX-License-Identifier: GPL-2.0-only
use std::{
    env,
    path::{Path, PathBuf},
};

fn verify_artifact(path: &Path) {
    assert!(
        path.is_file(),
        "missing native artifact: {}",
        path.display()
    );
    let text = path.to_str().expect("native paths must be UTF-8");
    assert!(
        !text.contains(['\n', '\r', ',']),
        "unsupported native path characters"
    );
    println!("cargo:rerun-if-changed={text}");
}

fn configure_structural() {
    println!("cargo:rustc-check-cfg=cfg(ggml_structural_native)");
    println!("cargo:rerun-if-env-changed=GGML_STRUCTURAL_DIR");
    if env::var_os("CARGO_FEATURE_GGML_STRUCTURAL").is_none() {
        return;
    }
    let Some(value) = env::var_os("GGML_STRUCTURAL_DIR") else {
        return;
    };
    assert_eq!(
        env::var("CARGO_CFG_TARGET_OS").unwrap(),
        "linux",
        "structural linkage currently requires Linux"
    );
    let root = PathBuf::from(value);
    assert!(root.is_absolute(), "GGML_STRUCTURAL_DIR must be absolute");
    let root = root.canonicalize().expect("GGML_STRUCTURAL_DIR must exist");
    let libs = root.join("build/src");
    for path in [root.join("libstructural.so"), libs.join("libggml-base.so")] {
        verify_artifact(&path);
    }
    println!("cargo:rustc-link-search=native={}", root.display());
    println!("cargo:rustc-link-lib=dylib=structural");
    println!("cargo:rustc-link-arg=-Wl,-rpath,{}", root.display());
    println!("cargo:rustc-link-arg=-Wl,-rpath,{}", libs.display());
    println!("cargo:rustc-cfg=ggml_structural_native");
}

fn configure_cuda_exec() {
    println!("cargo:rustc-check-cfg=cfg(ggml_cuda_exec_native)");
    println!("cargo:rerun-if-env-changed=GGML_CUDA_EXEC_DIR");
    if env::var_os("CARGO_FEATURE_GGML_CUDA_EXEC").is_none() {
        return;
    }
    let Some(value) = env::var_os("GGML_CUDA_EXEC_DIR") else {
        return;
    };
    assert_eq!(
        env::var("CARGO_CFG_TARGET_OS").unwrap(),
        "linux",
        "ggml-cuda-exec linkage currently requires Linux"
    );
    let root = PathBuf::from(value);
    assert!(root.is_absolute(), "GGML_CUDA_EXEC_DIR must be absolute");
    let root = root.canonicalize().expect("GGML_CUDA_EXEC_DIR must exist");
    let libs = root.join("build/src");
    let cuda_libs = libs.join("ggml-cuda");
    for path in [
        root.join("libggml_cuda_exec.so"),
        libs.join("libggml.so"),
        libs.join("libggml-base.so"),
        cuda_libs.join("libggml-cuda.so"),
    ] {
        verify_artifact(&path);
    }
    println!("cargo:rustc-link-search=native={}", root.display());
    println!("cargo:rustc-link-lib=dylib=ggml_cuda_exec");
    println!("cargo:rustc-link-arg=-Wl,-rpath,{}", root.display());
    println!("cargo:rustc-link-arg=-Wl,-rpath,{}", libs.display());
    println!("cargo:rustc-link-arg=-Wl,-rpath,{}", cuda_libs.display());
    println!("cargo:rustc-cfg=ggml_cuda_exec_native");
}

fn main() {
    configure_structural();
    configure_cuda_exec();
}
