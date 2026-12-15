use backend_nvidia::NvidiaEnvironment;

#[test]
#[ignore = "requires real NVIDIA driver, CUDA 12/13 toolkit and libraries; environment probe only"]
fn gpu_environment_probe() {
    let environment = NvidiaEnvironment::detect().expect("NVIDIA preflight failed");
    println!("{environment:#?}");
    // This test checks installed environment only, never numerical execution.
}

#[test]
#[ignore = "GPU execution adapter pending; must fail until real device execution exists"]
fn gpu_decoder_execution_gate() {
    let environment = NvidiaEnvironment::detect().expect("NVIDIA preflight failed");
    environment
        .require_execution()
        .expect("no validated GPU execution adapter");
}
