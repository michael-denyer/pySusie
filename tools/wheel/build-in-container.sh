#!/usr/bin/env bash
# Runs inside the manylinux_2_28 x86_64 image, started by tools/wheel/build.sh, with the sources
# in /src. Writes the build log to stderr and a tar of the sdist and wheel to stdout.
set -euo pipefail
exec 3>&1 1>&2

rustup_version=1.29.3
rustup_sha256=b1c8cb14e30889e7e2999e6b69e62d9e9b9ffc0f4df8180564d306d9680e6c55
export RUSTUP_HOME=/opt/rustup CARGO_HOME=/opt/cargo
export PATH=/opt/cargo/bin:/opt/python/cp312-cp312/bin:$PATH
cd /src

curl --proto '=https' --tlsv1.2 --fail --show-error --location --output /tmp/rustup-init \
  "https://static.rust-lang.org/rustup/archive/$rustup_version/x86_64-unknown-linux-gnu/rustup-init"
echo "$rustup_sha256  /tmp/rustup-init" | sha256sum --check
chmod +x /tmp/rustup-init
/tmp/rustup-init -y --no-modify-path --profile minimal --default-toolchain none
# Installs the toolchain rust-toolchain.toml names and makes it the default, because the sdist
# build below runs outside /src, where that file does not apply.
rustup toolchain install
rustup default "$(rustup show active-toolchain | cut -d ' ' -f 1)"
python -m pip install --no-cache-dir --require-hashes --only-binary :all: -r build-requirements.txt
rustc --version
maturin --version

mkdir /dist /sdist /from-sdist
maturin sdist --out /dist
maturin build --release --compatibility manylinux_2_28 --out /dist
tar -xzf /dist/*.tar.gz -C /sdist
(cd /sdist/* && maturin build --release --compatibility manylinux_2_28 --out /from-sdist)
python tools/wheel/check_artifacts.py /dist
auditwheel show /dist/*.whl
bash tools/wheel/check-links.sh /dist/*.whl
echo "wheel built from the sdist: $(ls /from-sdist)"
tar -C /dist -cf - . >&3
