# The parity oracle: R 4.5.2 on x86_64 Linux with reference BLAS and LAPACK, and susieR 2.0.0.
# rocker/r-ver ships OpenBLAS as the active BLAS; OpenBLAS changes bits with CPU model and thread
# count, so the alternatives are switched to Ubuntu's reference libblas3 and liblapack3.
FROM rocker/r-ver:4.6.2@sha256:b344cf44c8cfb787d9e091cb88a9694fbc771e7600edaa7b545030babfc05bf3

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
