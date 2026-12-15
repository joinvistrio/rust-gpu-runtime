// SPDX-License-Identifier: GPL-2.0-only
use runtime_inference::BackendRequest;
use std::path::PathBuf;

fn run() -> Result<(), String> {
    let mut model = PathBuf::from("tests/fixtures/oracle_decoder");
    let mut backend_kind = String::from("cpu");
    let mut device: Option<u32> = None;
    let mut warmup = 2;
    let mut repetitions = 5;
    let mut tokens = vec![1, 3];
    let mut args = std::env::args().skip(1);
    while let Some(flag) = args.next() {
        let value = args
            .next()
            .ok_or_else(|| format!("missing value for {flag}"))?;
        match flag.as_str() {
            "--backend" if value == "cpu" || value == "nvidia" => backend_kind = value,
            "--backend" => return Err(format!("unknown backend {value}")),
            "--device" => {
                device = Some(value.parse().map_err(|_| "invalid device")?);
            }
            "--fixture" if value == "tiny_decoder" => {}
            "--fixture" => return Err("unknown fixture; use --model for a directory".into()),
            "--model" => model = value.into(),
            "--warmup" => warmup = value.parse().map_err(|_| "invalid warmup")?,
            "--repetitions" => repetitions = value.parse().map_err(|_| "invalid repetitions")?,
            "--tokens" => {
                tokens = value
                    .split(',')
                    .map(|s| s.parse().map_err(|_| "invalid token"))
                    .collect::<Result<_, _>>()?
            }
            _ => return Err(format!("unknown option {flag}")),
        }
    }
    let backend = match backend_kind.as_str() {
        "cpu" => {
            if device.is_some() {
                return Err("--device is only valid with --backend nvidia".into());
            }
            BackendRequest::Cpu
        }
        "nvidia" => BackendRequest::Nvidia {
            ordinal: device.unwrap_or(0),
        },
        _ => unreachable!(),
    };
    let report =
        runtime_bench::measure_with_backend(&model, backend, &tokens, warmup, repetitions)?;
    println!(
        "{}",
        serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?
    );
    Ok(())
}

fn main() {
    if let Err(error) = run() {
        eprintln!("{error}");
        std::process::exit(2);
    }
}
