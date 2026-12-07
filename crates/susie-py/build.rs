//! Sets `cfg(oracle_profile)` where susie-core has an oracle profile, as its own build script
//! does: x86_64 Linux and macOS arm64. Elsewhere every fit is refused.

fn main() {
    println!("cargo::rustc-check-cfg=cfg(oracle_profile)");
    let arch = std::env::var("CARGO_CFG_TARGET_ARCH").unwrap_or_default();
    let os = std::env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    if matches!(
        (arch.as_str(), os.as_str()),
        ("x86_64", "linux") | ("aarch64", "macos")
    ) {
        println!("cargo::rustc-cfg=oracle_profile");
    }
}
