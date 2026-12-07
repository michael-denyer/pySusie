# Rust toolchain on top of the oracle image, so kernel tests run against the oracle's own glibc
# 2.39 libm and its x87 environment. Build with oracle/kernels/test-linux.sh, which also runs it.
FROM susie-oracle:dev

RUN apt-get update \
 && apt-get install -y --no-install-recommends curl ca-certificates \
 && rm -rf /var/lib/apt/lists/*

ARG RUST_TOOLCHAIN=1.97.0
ENV RUSTUP_HOME=/opt/rustup CARGO_HOME=/opt/cargo PATH=/opt/cargo/bin:$PATH
RUN curl -SfL https://sh.rustup.rs -o /tmp/rustup-init.sh \
 && sh /tmp/rustup-init.sh -y --profile minimal --default-toolchain "${RUST_TOOLCHAIN}" --component clippy,rustfmt \
 && rm /tmp/rustup-init.sh \
 && rustc --version
