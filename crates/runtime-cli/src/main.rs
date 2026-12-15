use runtime_inference::{BackendRequest, InferenceSession};
use serde_json::json;
use std::{collections::BTreeMap, path::Path};

fn execute() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args == ["--help"] {
        println!(
            "runtime-cli --model PATH --tokens 1,3 [--backend cpu|nvidia] [--device N] [--generate N]"
        );
        return Ok(());
    }
    if !args.len().is_multiple_of(2) {
        return Err("expected --option value pairs; use --help".into());
    }
    let mut options = BTreeMap::new();
    for pair in args.as_chunks::<2>().0 {
        if !["--model", "--tokens", "--backend", "--device", "--generate"]
            .contains(&pair[0].as_str())
        {
            return Err(format!("unknown option {}", pair[0]));
        }
        if options.insert(pair[0].as_str(), pair[1].as_str()).is_some() {
            return Err(format!("duplicate option {}", pair[0]));
        }
    }
    let path = options.get("--model").ok_or("--model is required")?;
    let tokens: Vec<u32> = options
        .get("--tokens")
        .ok_or("--tokens is required")?
        .split(',')
        .map(|t| {
            t.parse::<u32>()
                .map_err(|_| "tokens must be comma-separated unsigned integers".to_string())
        })
        .collect::<Result<_, _>>()?;
    let device_arg = options.get("--device").copied();
    let backend = match options.get("--backend").copied().unwrap_or("cpu") {
        "cpu" => {
            if device_arg.is_some() {
                return Err("--device is only valid with --backend nvidia".into());
            }
            BackendRequest::Cpu
        }
        "nvidia" => {
            let ordinal: u32 = device_arg
                .unwrap_or("0")
                .parse()
                .map_err(|_| "--device must be a nonnegative integer")?;
            BackendRequest::Nvidia { ordinal }
        }
        other => return Err(format!("unknown backend {other}")),
    };
    let generate: usize = options
        .get("--generate")
        .copied()
        .unwrap_or("0")
        .parse()
        .map_err(|_| "--generate must be a nonnegative integer")?;
    let mut session =
        InferenceSession::load(Path::new(path), backend).map_err(|e| e.to_string())?;
    session.prefill(&tokens).map_err(|e| e.to_string())?;
    let mut generated = Vec::new();
    for _ in 0..generate {
        generated.push(session.decode_one().map_err(|e| e.to_string())?);
    }
    let output = json!({
        "backend": session.backend_name(),
        "device": session.device_label(),
        "generated": generated,
        "token_count": session.token_count(),
        "logits": session.logits().map_err(|e| e.to_string())?,
        "execution": session.execution_mode(),
    });
    println!(
        "{}",
        serde_json::to_string(&output).map_err(|e| e.to_string())?
    );
    session.close();
    Ok(())
}

fn main() {
    if let Err(error) = execute() {
        eprintln!("{error}");
        std::process::exit(2);
    }
}
