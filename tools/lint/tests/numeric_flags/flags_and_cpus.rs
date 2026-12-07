use crate::{fires_on, messages, quoted};

#[test]
fn fires_on_fast_math_and_its_relatives() {
    assert!(fires_on("Dockerfile", "ENV CFLAGS=\"-O2 -ffast-math\"\n"));
    assert!(fires_on("tools/build.sh", "gcc -Ofast -c kernel.c\n"));
    assert!(fires_on(
        "tools/build.sh",
        "gcc -funsafe-math-optimizations -c kernel.c\n"
    ));
    assert!(fires_on(
        "tools/build.sh",
        "clang -ffp-model=fast -c kernel.c\n"
    ));
    assert!(fires_on("Cargo.toml", "[features]\nfast-math = []\n"));
}

#[test]
fn fires_on_host_tuned_builds() {
    assert!(fires_on(
        ".cargo/config.toml",
        "[build]\nrustflags = [\"-C\", \"target-cpu=native\"]\n"
    ));
    assert!(fires_on(
        ".github/workflows/ci.yml",
        "env:\n  RUSTFLAGS: -Ctarget-cpu=native\n"
    ));
    assert!(fires_on(
        "tools/build.sh",
        "gcc -march=native -c kernel.c\n"
    ));
}

#[test]
fn fires_on_any_cpu_but_a_portable_baseline() {
    // rustc 1.97 turns `fma` on for 53 of its 131 x86_64 CPUs, `x86-64-v3` and `haswell` among
    // them, and none for `x86-64`, `x86-64-v2` or `generic`.
    for flags in [
        "[build]\nrustflags = [\"-C\", \"target-cpu=x86-64-v3\"]\n",
        "[build]\nrustflags = [\"-Ctarget_cpu=haswell\"]\n",
    ] {
        assert!(fires_on(".cargo/config.toml", flags), "{flags:?}");
    }
    for flags in [
        "gcc -O2 -march=x86-64-v3 -c kernel.c\n",
        "gfortran -O2 -mcpu=apple-m1 -c dgemm.f\n",
        "CFLAGS=\"-march='skylake'\"\n",
    ] {
        assert!(fires_on("tools/build.sh", flags), "{flags:?}");
    }
    assert!(fires_on(
        "crates/x/build.rs",
        "const FLAGS: &[&str] = &[\"-O2\", \"-mcpu=apple-m1\"];\n"
    ));
    for flags in [
        "gcc -O2 -march=x86-64-v2 -mtune=haswell -c kernel.c\n",
        "gcc -O2 -mcpu=generic -c kernel.c\n",
        "gcc -O2 -march=armv8-a -c kernel.c\n",
        "gcc -O2 -march=armv8-a+crc -mcpu=generic+crc -c kernel.c\n",
        "RUSTFLAGS=\"-C target-cpu=x86-64\"\n",
        "echo \"build with -march=x86-64.\"\n",
        "echo \"build with `-march=x86-64`\"\n",
        "grep -e '-march=x86-64$' Makeconf\n",
        "grep -e '-march=x86-64%' Makeconf\n",
    ] {
        assert!(!fires_on("tools/build.sh", flags), "{flags:?}");
    }
}

/// The messages `check` gives for one file.
#[test]
fn names_the_flag_and_why_it_is_refused() {
    assert_eq!(
        messages("tools/build.sh", "CFLAGS=-march=native\n"),
        ["`-march=native`: a host-tuned build is not reproducible across machines"]
    );
    let tuned = messages("crates/x/build.rs", "b.flag(\"-march=\\\"haswell\\\"\");\n");
    assert_eq!(tuned.len(), 1);
    assert!(
        tuned[0].starts_with("`-march=haswell`: a CPU-tuned build can turn FMA on"),
        "{tuned:?}"
    );
    let variable = messages("tools/build.sh", "gcc -march=$CPU -c kernel.c\n");
    assert!(
        variable[0].starts_with("`-march=$CPU`: a CPU named by a variable"),
        "{variable:?}"
    );
}

/// The flags the messages for one file quote, which is the text between the first two backticks.
#[test]
fn quotes_the_whole_flag() {
    for (rel, content, flag) in [
        ("tools/build.sh", "gcc -mavx512f -c k.c\n", "-mavx512f"),
        (
            "tools/build.sh",
            "gcc -mavx10.1-256 -c k.c\n",
            "-mavx10.1-256",
        ),
        ("tools/build.sh", "cl /arch:AVX10.1 k.c\n", "/arch:AVX10.1"),
        (
            ".cargo/config.toml",
            "[build]\nrustflags = [\"-C\", \"target-feature=+crt-static\", \"-C\", \"target-feature=+avx512vl\"]\n",
            "target-feature=+avx512vl",
        ),
        (
            "tools/build.sh",
            "gcc -march=$(TARGET_CPU) -c k.c\n",
            "-march=$(TARGET_CPU)",
        ),
        (
            ".github/workflows/x.yml",
            "env:\n  RUSTFLAGS: -C target-cpu=${{ matrix.cpu }}\n",
            "target-cpu=${{ matrix.cpu }}",
        ),
        (
            "tools/build.sh",
            "gcc -march=${CPU} -c k.c\n",
            "-march=${CPU}",
        ),
        (
            "src/k.c",
            "__attribute__((target(\"avx2,fma\"))) void k(void);\n",
            "target(\"avx2,fma\")",
        ),
    ] {
        assert_eq!(quoted(rel, content), [flag], "{content:?}");
    }
}

#[test]
fn fires_on_clangs_amx_avx512_flag() {
    // clang 21 defines `__FMA__` for `-mamx-avx512` and emits `vfmadd213sd` under it. rustc 1.97's
    // `+amx-avx512` keeps `mul_add` a call to libm's `fma`, so that spelling stays allowed.
    assert!(fires_on(
        "tools/build.sh",
        "clang -O2 -mamx-avx512 -c k.c\n"
    ));
    assert!(!fires_on(
        "tools/build.sh",
        "clang -O2 -mavx2 -mno-amx-avx512 -c k.c\n"
    ));
    assert!(!fires_on(
        ".cargo/config.toml",
        "[build]\nrustflags = [\"-C\", \"target-feature=+amx-avx512\"]\n"
    ));
}

#[test]
fn fires_on_intel_codes_with_fma_and_clang_cls_dash_arch() {
    for flags in [
        "icx -O2 -xHASWELL -c k.c\n",
        "icx -O2 -xSAPPHIRERAPIDS -c k.c\n",
        "icx -O2 -xhost -c k.c\n",
        "icx -O2 -axAVX,CORE-AVX2 -c k.c\n",
        "clang-cl -arch:AVX2 k.c\n",
    ] {
        assert!(fires_on("tools/build.sh", flags), "{flags:?}");
    }
    for flags in [
        "icx -O2 -xSSE4.2 -c k.c\n",
        "icx -O2 -axSSE4.2,AVX,CORE-AVX-I -c k.c\n",
        "icx -O2 -xATOM_SSSE3 -c k.c\n",
        "gcc -xc++ -c k.cc\n",
        "tar -xC /opt -f x.tar\n",
        "tar -xJC /opt -f x.tar.xz\n",
        "clang -arch arm64 -c k.c\n",
    ] {
        assert!(!fires_on("tools/build.sh", flags), "{flags:?}");
    }
}

#[test]
fn silent_on_identifiers_named_target_cpu() {
    for (rel, code) in [
        (
            "crates/x/build.rs",
            "let target_cpu = env::var(\"TARGET\").unwrap();\n",
        ),
        (
            "crates/x/src/lib.rs",
            "struct C { target_cpu: String }\nfn f() { let target_cpu: Option<&str> = None; }\n",
        ),
        (
            "tools/x.py",
            "def build(target_cpu: str):\n    cfg = {\"target_cpu\": cpu}\n    target_cpu = args.cpu\n    run(target_cpu=cpu)\ndef tune(target_cpu, native=False):\n    pass\n",
        ),
    ] {
        assert!(!fires_on(rel, code), "{code:?}");
    }
}

#[test]
fn fires_on_every_spelling_of_native() {
    for (rel, flags) in [
        ("Makefile", "TARGET_CPU := native\n"),
        ("CMakeLists.txt", "set(TARGET_CPU \"native\")\n"),
        ("tools/build.sh", "llc --mcpu=native x.ll\n"),
        ("tools/build.sh", "clang -cc1 -target-cpu native x.c\n"),
        ("tools/build.sh", "gcc -march=\"native\" x.c\n"),
    ] {
        assert!(fires_on(rel, flags), "{flags:?}");
    }
}

#[test]
fn fires_on_a_cpu_named_by_a_variable() {
    for flags in [
        "gcc -march=$(TARGET_CPU) -c kernel.c\n",
        "RUSTFLAGS=\"-C target-cpu=${CPU}\"\n",
        "env:\n  RUSTFLAGS: -C target-cpu=${{ matrix.cpu }}\n",
    ] {
        assert!(fires_on("tools/build.sh", flags), "{flags:?}");
    }
}

#[test]
fn fires_on_target_cpu_after_an_encoded_rustflags_separator() {
    for flags in [
        "export CARGO_ENCODED_RUSTFLAGS=\"-C\u{1f}target_cpu=haswell\"\n",
        "export CARGO_ENCODED_RUSTFLAGS=$'-C\\x1ftarget_cpu=haswell'\n",
    ] {
        assert!(fires_on("tools/build.sh", flags), "{flags:?}");
    }
}

#[test]
fn fires_on_a_cpu_computed_by_the_build() {
    for (rel, code) in [
        ("crates/x/build.rs", "b.flag(format!(\"-march={cpu}\"));\n"),
        (
            "crates/x/build.rs",
            "b.flag(&format!(\"-march={}\", cpu));\n",
        ),
        (
            "crates/x/build.rs",
            "cmd.env(\"RUSTFLAGS\", format!(\"-Ctarget-cpu={}\", cpu));\n",
        ),
        ("setup.py", "extra_compile_args=[\"-march=\" + cpu]\n"),
        ("setup.py", "extra_compile_args=[f\"-march={cpu}\"]\n"),
        ("setup.py", "extra_compile_args=[\"-march=%s\" % cpu]\n"),
        (
            "oracle/build.R",
            "Sys.setenv(PKG_CFLAGS = paste0(\"-march=\", cpu))\n",
        ),
        ("tools/build.sh", "gcc -march=`cat cpu.txt` -c k.c\n"),
        ("tools/build.sh", "gcc -march=%CPU% -c k.c\n"),
        ("tools/build.sh", "gcc -march=x86-64${LEVEL} -c k.c\n"),
    ] {
        let found = messages(rel, code);
        assert_eq!(found.len(), 1, "{code:?}");
        assert!(found[0].contains("a CPU named by a variable"), "{found:?}");
    }
}

#[test]
fn fires_on_llc_and_clang_cc1_cpu_flags() {
    for flags in [
        "llc --mcpu=haswell x.ll\n",
        "clang -cc1 -target-cpu haswell x.c\n",
        "clang -Xclang -target-cpu -Xclang haswell x.c\n",
        "clang -Xclang -target-cpu -Xclang native x.c\n",
    ] {
        assert!(fires_on("tools/build.sh", flags), "{flags:?}");
    }
    for flags in [
        "llc --mcpu=x86-64 x.ll\n",
        "clang -cc1 -target-cpu x86-64-v2 x.c\n",
    ] {
        assert!(!fires_on("tools/build.sh", flags), "{flags:?}");
    }
    assert!(!fires_on(
        "tools/x.py",
        "parser.add_argument(\"--target-cpu\", default=\"haswell\")\n"
    ));
}

#[test]
fn fires_on_other_compilers_cpu_and_fma_flags() {
    for flags in [
        "icx -O2 -xHost -c kernel.c\n",
        "icx -O2 -xCORE-AVX2 -c kernel.c\n",
        "icx -O2 -axCOMMON-AVX512 -c kernel.c\n",
        "cl /O2 /arch:AVX2 kernel.c\n",
        "clang -O2 -mxop -c kernel.c\n",
    ] {
        assert!(fires_on("tools/build.sh", flags), "{flags:?}");
    }
    for flags in [
        "gcc -xc -c kernel.c\n",
        "icx -O2 -xAVX -c kernel.c\n",
        "cl /O2 /arch:SSE2 kernel.c\n",
    ] {
        assert!(!fires_on("tools/build.sh", flags), "{flags:?}");
    }
    for code in [
        "__attribute__((target(\"arch=haswell\"))) void k(void) {}\n",
        "__attribute__((target(\"avx2,fma\"))) void k(void) {}\n",
    ] {
        assert!(fires_on("src/k.c", code), "{code:?}");
    }
    assert!(!fires_on(
        "src/k.c",
        "__attribute__((target(\"avx2\"))) void k(void) {}\n"
    ));
}
