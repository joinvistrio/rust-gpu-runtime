// SPDX-License-Identifier: GPL-2.0-only
use backend_nvidia::{NvidiaEnvironment, NvidiaError, ProbeData};

fn environment() -> NvidiaEnvironment {
    NvidiaEnvironment::from_probe(ProbeData {
        device_csv: Some("3, NVIDIA T4, 550.54.15, 7.5, 15360\n".into()),
        toolkit_version: Some("12.4".into()),
        driver_library: true,
        runtime_library: true,
        blas_library: true,
    })
    .unwrap()
}

#[test]
fn absent_device_is_rejected_before_adapter_selection() {
    assert_eq!(
        environment().require_execution_on(0),
        Err(NvidiaError::InvalidDeviceOrdinal(0))
    );
}

#[test]
fn candidate_metadata_never_authorizes_execution() {
    let expected = if cfg!(feature = "cuda-adapter") {
        NvidiaError::ExecutionAdapterUnavailable
    } else {
        NvidiaError::ExecutionFeatureDisabled
    };
    assert_eq!(environment().require_execution_on(3), Err(expected));
}

#[test]
fn legacy_execution_gate_still_rejects_execution() {
    assert_eq!(
        environment().require_execution(),
        Err(NvidiaError::ExecutionAdapterUnavailable)
    );
}
