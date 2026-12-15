fn main() {
    match backend_nvidia::NvidiaEnvironment::detect() {
        Ok(environment) => println!(
            "{environment:#?}\nStatus: {:?}",
            environment.support_status()
        ),
        Err(error) => {
            eprintln!("NVIDIA preflight: {error}");
            std::process::exit(2);
        }
    }
}
