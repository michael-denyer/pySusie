fn main() {
    // Kani sets `cfg(kani)` when it compiles the crate for verification.
    println!("cargo::rustc-check-cfg=cfg(kani)");
    // Opts in to harnesses too slow for the default and CI Kani runs.
    println!("cargo::rustc-check-cfg=cfg(kani_heavy)");
    // Set where the target has an oracle profile (`rmath::profile::Host`): x86_64 Linux and
    // macOS arm64. Fits and the tests against an oracle compile only there.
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
