use runtime_backend::{Backend, BackendSelection, RequiredCapabilities};
use runtime_core::{BackendError, DType, Device, Layout, Operation};

#[test]
fn explicit_cpu_selection_reports_its_real_capabilities() {
    let backend = BackendSelection::request(Device::Cpu, &RequiredCapabilities::default()).unwrap();
    assert_eq!(backend.device(), Device::Cpu);
    assert!(backend.capabilities().deterministic);
    assert!(!backend.capabilities().allows_cpu_fallback);
    assert!(backend
        .capabilities()
        .operations
        .contains(&Operation::Attention));
    backend.synchronize().unwrap();
}

#[test]
fn unsupported_requests_are_structured_and_never_fall_back() {
    for ordinal in [0, 1, i32::MAX] {
        assert!(matches!(
            BackendSelection::request(Device::Nvidia { ordinal }, &RequiredCapabilities::default()),
            Err(BackendError::UnsupportedDevice(Device::Nvidia { .. }))
        ));
    }
    assert!(matches!(
        BackendSelection::request(
            Device::Nvidia { ordinal: -1 },
            &RequiredCapabilities::default()
        ),
        Err(BackendError::InvalidDeviceOrdinal { ordinal: -1 })
    ));
    let mut required = RequiredCapabilities::default();
    required.dtypes.push(DType::BF16);
    assert!(matches!(
        BackendSelection::request(Device::Cpu, &required),
        Err(BackendError::UnsupportedDType(DType::BF16))
    ));
    required.dtypes.clear();
    required.layouts.push(Layout::Strided);
    assert!(matches!(
        BackendSelection::request(Device::Cpu, &required),
        Err(BackendError::UnsupportedLayout(Layout::Strided))
    ));
}

#[test]
fn all_decoder_operators_are_available_on_cpu() {
    let required = RequiredCapabilities {
        dtypes: vec![DType::F32],
        layouts: vec![Layout::Contiguous],
        operations: vec![
            Operation::Embedding,
            Operation::Linear,
            Operation::RmsNorm,
            Operation::Rope,
            Operation::Attention,
            Operation::SwiGlu,
            Operation::Residual,
            Operation::Logits,
        ],
    };
    assert!(BackendSelection::request(Device::Cpu, &required).is_ok());
}
