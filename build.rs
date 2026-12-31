#[cfg(all(target_os = "macos", feature = "metal"))]
fn main() {
    use std::process::Command;
    let out = std::path::PathBuf::from(std::env::var_os("OUT_DIR").unwrap());
    println!("cargo:rerun-if-changed=metal/dispatch.m");
    assert!(Command::new("clang")
        .args(["-O3", "-fobjc-arc", "-c", "metal/dispatch.m", "-o"])
        .arg(out.join("dispatch.o"))
        .status()
        .unwrap()
        .success());
    assert!(Command::new("ar")
        .arg("rcs")
        .arg(out.join("libdispatch_swph.a"))
        .arg(out.join("dispatch.o"))
        .status()
        .unwrap()
        .success());
    println!("cargo:rustc-link-search=native={}", out.display());
    println!("cargo:rustc-link-lib=static=dispatch_swph");
    println!("cargo:rustc-link-lib=framework=Metal");
    println!("cargo:rustc-link-lib=framework=Foundation");
    println!("cargo:rustc-link-lib=objc");
}

#[cfg(not(all(target_os = "macos", feature = "metal")))]
fn main() {}
