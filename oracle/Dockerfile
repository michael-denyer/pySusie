# The parity oracle: R 4.5.2 on x86_64 Linux with reference BLAS and LAPACK, and susieR 2.0.0.
# rocker/r-ver ships OpenBLAS as the active BLAS; OpenBLAS changes bits with CPU model and thread
# count, so the alternatives are switched to Ubuntu's reference libblas3 and liblapack3.
FROM rocker/r-ver:4.5.2@sha256:fd4ccdd3a4a6f7ef805e2daeee2a0fe3bf126bc231f36351223baecf5a595a4c AS oracle

RUN update-alternatives --set libblas.so.3-x86_64-linux-gnu /usr/lib/x86_64-linux-gnu/blas/libblas.so.3 \
 && update-alternatives --set liblapack.so.3-x86_64-linux-gnu /usr/lib/x86_64-linux-gnu/lapack/liblapack.so.3

# Package versions come from the dated p3m snapshot the base image pins in options("repos").
RUN install2.r --error --skipinstalled matrixStats mixsqp Rfast reshape crayon ggplot2 cpp11 cpp11armadillo jsonlite

ARG SUSIER_SHA=4134b03dceb0e7c0e1a8885a926781ba4b0d6743
ARG SUSIER_SHA256=c9005cf0d1585df25b17dd7f78d1f0a919bb14a8c23d48c8f2ce8be0088fe28d
RUN Rscript -e 'download.file(sprintf("https://github.com/stephenslab/susieR/archive/%s.tar.gz", Sys.getenv("SUSIER_SHA")), "/tmp/susieR.tar.gz", mode = "wb")' \
 && echo "${SUSIER_SHA256}  /tmp/susieR.tar.gz" | sha256sum --check \
 && mkdir -p /opt/susieR-src \
 && tar -xzf /tmp/susieR.tar.gz -C /opt/susieR-src --strip-components=1 \
 && R CMD INSTALL /opt/susieR-src \
 && rm /tmp/susieR.tar.gz \
 && echo "${SUSIER_SHA}" > /opt/susieR-src/SHA

RUN Rscript -e 'b <- extSoftVersion()[["BLAS"]]; l <- La_library(); cat("BLAS", b, "\nLAPACK", l, "\n"); stopifnot(grepl("/blas/libblas", b), grepl("/lapack/liblapack", l)); library(susieR); cat("susieR", as.character(packageVersion("susieR")), "\n")'

WORKDIR /work

# Rust toolchain on top of the oracle, so kernel tests run against the oracle's own glibc 2.39 libm
# and its x87 environment. oracle/kernels/test-linux.sh builds it with --target kernels and runs it.
FROM oracle AS kernels

RUN apt-get update \
 && apt-get install -y --no-install-recommends curl ca-certificates \
 && rm -rf /var/lib/apt/lists/*

ARG RUST_TOOLCHAIN=1.97.0
ARG RUSTUP_VERSION=1.29.3
ARG RUSTUP_SHA256=b1c8cb14e30889e7e2999e6b69e62d9e9b9ffc0f4df8180564d306d9680e6c55
ENV RUSTUP_HOME=/opt/rustup CARGO_HOME=/opt/cargo PATH=/opt/cargo/bin:$PATH
RUN curl --proto '=https' --tlsv1.2 --fail --show-error --location \
      --output /tmp/rustup-init \
      "https://static.rust-lang.org/rustup/archive/${RUSTUP_VERSION}/x86_64-unknown-linux-gnu/rustup-init" \
 && echo "${RUSTUP_SHA256}  /tmp/rustup-init" | sha256sum --check \
 && chmod +x /tmp/rustup-init \
 && /tmp/rustup-init -y --no-modify-path --profile minimal --default-toolchain "${RUST_TOOLCHAIN}" --component clippy,rustfmt \
 && rm /tmp/rustup-init \
 && rustc --version

# The last stage is the default target, so a plain build still gives the oracle alone.
FROM oracle
