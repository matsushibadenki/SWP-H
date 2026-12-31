use std::path::PathBuf;
use swph::adaptive::{experiment, Backend};

fn main() -> Result<(), String> {
    let mut args = std::env::args().skip(1);
    let mode = args.next().unwrap_or_else(|| "cpu".into());
    let mut backend = match mode.as_str() {
        "cpu" => Backend::default(),
        "metal" => Backend::metal()?,
        _ => return Err("expected cpu or metal, followed by an optional output directory".into()),
    };
    let path = PathBuf::from(
        args.next()
            .unwrap_or_else(|| format!("runs/adaptive-{mode}")),
    );
    experiment::run(&path, &mut backend).map_err(|e| e.to_string())?;
    println!("Completed {mode} study in {}", path.display());
    Ok(())
}
