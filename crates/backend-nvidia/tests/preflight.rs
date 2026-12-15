use backend_nvidia::{NvidiaEnvironment, NvidiaError, ProbeData, SupportStatus};
fn valid() -> ProbeData {
    ProbeData {
        device_csv: Some("0, NVIDIA T4, 550.54.15, 7.5, 15360\n".into()),
        toolkit_version: Some("12.4".into()),
        driver_library: true,
        runtime_library: true,
        blas_library: true,
    }
}
#[test]
fn missing_driver_is_explicit() {
    let mut p = valid();
    p.device_csv = None;
    assert_eq!(
        NvidiaEnvironment::from_probe(p),
        Err(NvidiaError::MissingDriver)
    );
}
#[test]
fn missing_libraries_and_toolkit_fail() {
    for field in 0..3 {
        let mut p = valid();
        match field {
            0 => p.driver_library = false,
            1 => p.runtime_library = false,
            _ => p.blas_library = false,
        }
        assert!(matches!(
            NvidiaEnvironment::from_probe(p),
            Err(NvidiaError::MissingLibrary(_))
        ));
    }
    let mut p = valid();
    p.toolkit_version = None;
    assert_eq!(
        NvidiaEnvironment::from_probe(p),
        Err(NvidiaError::MissingToolkit)
    );
}
#[test]
fn malformed_and_incompatible_metadata_fail() {
    for csv in [
        "garbage",
        "0,T4,550.54.15,6.1,15360",
        "0,T4,450.80.02,7.5,15360",
        "0,T4,580.beta,7.5,15360",
        "0,T4,550.54.15,7.5,0",
    ] {
        let mut p = valid();
        p.device_csv = Some(csv.into());
        assert!(NvidiaEnvironment::from_probe(p).is_err(), "{csv}");
    }
    for (toolkit, low_driver, ok_driver) in [
        ("12.8", "560.35.03", "570.124.06"),
        ("12.9", "570.124.06", "575.51.03"),
    ] {
        let mut low = valid();
        low.toolkit_version = Some(toolkit.into());
        low.device_csv = Some(format!("0, NVIDIA T4, {low_driver}, 7.5, 15360\n"));
        assert_eq!(
            NvidiaEnvironment::from_probe(low),
            Err(NvidiaError::IncompatibleDriver(low_driver.into()))
        );

        let mut ok = valid();
        ok.toolkit_version = Some(toolkit.into());
        ok.device_csv = Some(format!("0, NVIDIA T4, {ok_driver}, 7.5, 15360\n"));
        assert!(NvidiaEnvironment::from_probe(ok).is_ok());
    }
    for unsupported in ["11.8", "12.10", "13.10", "14.0", "12.+4", "13.0.1", ""] {
        let mut p = valid();
        p.toolkit_version = Some(unsupported.into());
        assert!(
            matches!(
                NvidiaEnvironment::from_probe(p),
                Err(NvidiaError::UnsupportedToolkit(_))
            ),
            "expected UnsupportedToolkit for {unsupported:?}"
        );
    }
    let mut p = valid();
    p.toolkit_version = Some("13.0".into());
    assert_eq!(
        NvidiaEnvironment::from_probe(p),
        Err(NvidiaError::IncompatibleDriver("550.54.15".into()))
    );
}
#[test]
fn cuda_13_candidate_requires_r580_driver_and_stays_untested() {
    let mut p = valid();
    p.device_csv = Some("0, Tesla T4, 580.82.07, 7.5, 15360\n".into());
    p.toolkit_version = Some("13.0".into());
    let e = NvidiaEnvironment::from_probe(p).unwrap();
    assert_eq!(e.devices[0].name, "Tesla T4");
    assert_eq!(e.toolkit_version, "13.0");
    assert_eq!(e.support_status(), SupportStatus::CandidateUntested);
    assert_eq!(
        e.require_execution(),
        Err(NvidiaError::ExecutionAdapterUnavailable)
    );
}
#[test]
fn candidate_environment_never_claims_execution_support() {
    let e = NvidiaEnvironment::from_probe(valid()).unwrap();
    assert_eq!(e.devices[0].name, "NVIDIA T4");
    assert_eq!(e.support_status(), SupportStatus::CandidateUntested);
    assert_eq!(
        e.require_execution(),
        Err(NvidiaError::ExecutionAdapterUnavailable)
    );
}
