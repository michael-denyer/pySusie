# pySusie

![pySusie — Bayesian fine-mapping in Python](https://raw.githubusercontent.com/michael-denyer/pySusie/main/docs/assets/pysusie-header.png)

[![Release](https://img.shields.io/github/v/release/michael-denyer/pySusie)](https://github.com/michael-denyer/pySusie/releases/latest)
[![PyPI](https://img.shields.io/pypi/v/pysusie-v2)](https://pypi.org/project/pySusie-v2/)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24974327.svg)](https://doi.org/10.5281/zenodo.24974327)
[![CI](https://github.com/michael-denyer/pySusie/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/michael-denyer/pySusie/actions/workflows/ci.yml)
[![Native x86-64 validation](https://github.com/michael-denyer/pySusie/actions/workflows/native-probe.yml/badge.svg?branch=main)](https://github.com/michael-denyer/pySusie/actions/workflows/native-probe.yml)
[![macOS arm64 validation](https://github.com/michael-denyer/pySusie/actions/workflows/parity-macos.yml/badge.svg?branch=main)](https://github.com/michael-denyer/pySusie/actions/workflows/parity-macos.yml)
[![License: GPL-2.0-or-later](https://img.shields.io/badge/license-GPL--2.0--or--later-blue)](https://github.com/michael-denyer/pySusie/blob/main/LICENSE)

When nearby genetic variants are correlated, several can show an association with the same trait.
pySusie estimates how likely each variant is to contribute to the signal and groups plausible
candidates for each effect into a *credible set*.

![Genotypes and a trait, or summary statistics and linkage disequilibrium, feed a SuSiE model that returns per-variant inclusion probabilities and credible sets.](https://raw.githubusercontent.com/michael-denyer/pySusie/main/docs/assets/fine-mapping.png)

## Build and install

Install `pySusie-v2` on CPython 3.10+ for macOS arm64 or manylinux 2.28 x86-64.

```bash
python -m pip install pySusie-v2
```

Import it as `pysusie`. The PyPI distribution named `pysusie` belongs to another project and
shares the import name. Use a fresh environment if you have installed it. For plotting, install
`'pySusie-v2[plot]'` on Python 3.11+. [Source builds](https://github.com/michael-denyer/pySusie/blob/main/docs/build-and-validation.md#build-from-source)
and [release wheels with checksums](https://github.com/michael-denyer/pySusie/releases/latest) are also available.

## Fine-map a locus

This four-variant example fits one effect using association z-scores, a linkage disequilibrium
(LD) correlation matrix in the same variant order, and the study sample size.

```python
import numpy as np
import pysusie

z = np.array([0.2, 6.1, 6.0, -0.3])
R = np.eye(4)
R[1, 2] = R[2, 1] = 0.98

fit = pysusie.susie_rss(z, R, n=500, L=1)
print(fit.pip.round(3))  # [0.    0.625 0.375 0.   ]
if fit.sets is not None:
    print(fit.sets.cs)   # (array([1, 2]),)
```

Variants 1 and 2 (counting from zero) have posterior inclusion probabilities of about 63% and 37%.
Their high correlation makes them hard to distinguish, and both appear in the same 95% credible
set. With labelled inputs, use [`check_variant_order=True`](https://github.com/michael-denyer/pySusie/blob/main/docs/python-api.md#checking-variant-order)
to catch a mismatch between the z-scores and LD matrix before fitting.
With individual-level genotypes `X` and a trait vector `y`, use `pysusie.susie(X, y)`.

## Performance

For a synthetic SuSiE-RSS locus with 5,000 variants and 600 samples, measured on an Apple M5 Pro,
pySusie 0.3.0 was faster and used less peak process memory than susieR 2.0.0:

| pySusie threads | susieR time | pySusie time | Speedup | susieR peak memory | pySusie peak memory |
|---|---:|---:|---:|---:|---:|
| 1 | 1.350 s | 0.216 s | 6.2× | 1,439 MiB | 420 MiB |
| Default | 1.307 s | 0.171 s | 7.6× | 1,401 MiB | 421 MiB |

Times and peak resident memory are medians of seven paired runs. The time is for one fit after
a warm-up fit; peak memory covers the whole process, including loading the inputs and both fits.
susieR used R's single-threaded reference BLAS; pySusie's default permits all available cores.
These numbers describe this workload and machine, not every fit. See the
[benchmark details](https://github.com/michael-denyer/pySusie/blob/main/docs/benchmark-macos-2026-12.md)
for the setup and measurements.

## Documentation

pySusie is a Rust port of [susieR](https://github.com/stephenslab/susieR) 2.0.0 with a Python API.
Its validation suite checks supported fits bit for bit against pinned R oracles on Linux and macOS.

- [Python API guide](https://github.com/michael-denyer/pySusie/blob/main/docs/python-api.md) — fitting options, sparse inputs, LD diagnostics, posterior summaries, and cross-trait analysis.
- [Feature coverage and divergences](https://github.com/michael-denyer/pySusie/blob/main/docs/susier-divergences.md) — supported susieR calls and platform-specific limits.
- [Build and reproduce the results](https://github.com/michael-denyer/pySusie/blob/main/docs/build-and-validation.md) — source builds, oracles, and parity tests.
- [Validation gates](https://github.com/michael-denyer/pySusie/blob/main/docs/validation.md), [test corpus](https://github.com/michael-denyer/pySusie/blob/main/docs/corpus.md), and [golden-case format](https://github.com/michael-denyer/pySusie/blob/main/docs/golden-format.md) — how numerical agreement is tested.
- [SuSiE-RSS paper](https://doi.org/10.1371/journal.pgen.1010299) — Zou et al. (2022), *Fine-mapping from summary data with the “Sum of Single Effects” model*.

## License

[GPL-2.0-or-later](https://github.com/michael-denyer/pySusie/blob/main/LICENSE). See [NOTICE](https://github.com/michael-denyer/pySusie/blob/main/NOTICE) for upstream credits and [licenses](https://github.com/michael-denyer/pySusie/tree/main/licenses) for third-party license texts.
