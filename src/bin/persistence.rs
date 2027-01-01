use std::path::PathBuf;
use swph::adaptive::{experiment::renewal_run, Backend};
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
            .unwrap_or_else(|| format!("runs/persistence-{mode}")),
    );
    renewal_run::run_persistence(&path, &mut backend, args.next().as_deref() == Some("pilot"))
        .map_err(|e| e.to_string())
}
