# Golden case format, version 1

A golden case records one call into susieR on the oracle and everything it returned, so the Rust
port can be checked against it bit for bit. The R writer is `oracle/R/golden.R`. The Rust reader
lives in `crates/parity`. `tests/fixtures/golden/example-rss/` is a committed example produced by
`oracle/fixtures/make_example.R`. Both sides test against its bytes.

## Layout

A case is a directory. It holds `manifest.json` and one binary file per numeric leaf.

```text
<case-id>/
  manifest.json
  v0001.f64
  v0002.i32
  v0003.lgl
  ...
```

Leaf files are numbered in the order the writer visits them. Their names carry no meaning beyond
the extension. Committed fixtures live under `tests/fixtures/golden/`. Generated corpora live under
`corpus/<slice>/<case-id>/` and are never committed. `oracle/corpus.lock` holds their SHA-256 sums.

## Manifest

`manifest.json` is one JSON object. Every key below is required, and no other key is allowed.

| Key | Type | Meaning |
|---|---|---|
| `format` | string | Always `susie-golden` |
| `format_version` | integer | Always `1` for this document |
| `case_id` | string | The directory name |
| `call` | string | The R call, as R source text |
| `seed` | integer or null | The `set.seed` value used before the call, or null |
| `oracle` | object | R version, platform, `sizeof_longdouble`, BLAS and LAPACK paths, glibc, susieR SHA, package versions, RNG kind |
| `inputs` | node | The call's arguments as a named list |
| `output` | node | The returned object |
| `messages` | array | Every message and warning raised during the call, in order |
| `trace` | array | Per-effect state after each `single_effect_update()` call, when traced |

A `messages` entry is `{"class": "message" | "warning", "text": "<conditionMessage>"}`.

A `trace` entry is `{"iter": <int>, "l": <int>, "fields": <node>}`. `iter` counts from 1 and
increments when `l` is 1. `l` is susieR's 1-based effect index. `fields` is a named list with
`alpha`, `mu` and `mu2` (that effect's row), `V`, `lbf`, `KL` (that effect's entry) and `sigma2`.

## Nodes

Every value is a node object with a `kind`.

| `kind` | Other keys | Data |
|---|---|---|
| `null` | none | R `NULL` |
| `f64` | `shape`, `file` | IEEE 754 binary64, little-endian, 8 bytes each |
| `i32` | `shape`, `file` | R integer, little-endian two's complement, 4 bytes each |
| `lgl` | `shape`, `file` | R logical as 4-byte integers. `TRUE` is 1, `FALSE` is 0 |
| `str` | `shape`, `values` | R character, as a JSON array of strings, with null for `NA` |
| `list` | `items`, optional `names` | R list or data frame, `items` in order |

`shape` is the R `dim` attribute, or `[length]` for a vector without one, so it is never empty.
Data is stored in R's column-major order. A leaf's `file` ends in its kind, as in `v0001.f64`. A
list's `names` array has one entry per item when the list is named. Each entry is a string, or
null for an `NA` name, which R gives the names left unset when only some are assigned:
`x <- list(1, 2); names(x)[2] <- "b"` has the names `NA` and `"b"`, written `[null, "b"]`. An
empty name is `""`, and a list's names may repeat.

Any node may carry `attrs`, a `list` node whose `names` are attribute names (`names`, `dimnames`,
`class`, `row.names`, and any other). `dim` is never repeated in `attrs`, because `shape` holds it.
Attribute names are unique, as in R. An `attrs` list carries no `attrs` of its own.

## Limits

The reader refuses a case that breaks any of these limits before it reads the file in question:

- A leaf file holds at most 4 GiB, and its size must equal the size its `shape` needs.
- `manifest.json` holds at most 1 GiB.
- The manifest and every leaf file are regular files, not symbolic links, pipes, devices or
  directories.

serde_json refuses a manifest whose arrays and objects nest 128 or more deep. Each list takes two
of those levels, its node object and its `items` array. So a node under `inputs` or `output` can
nest 62 lists when the innermost holds an item, or 63 when it is empty, counting an `attrs` list as
one of them. A `trace` record's `fields` allows one list fewer.

## Missing values and comparison

| Kind | NA encoding | How the parity check compares it |
|---|---|---|
| `f64` | R's `NA_real_`, a NaN whose low 32 bits are 1954 | Classify each value as NA (NaN with low word 1954), other NaN, or a number. NA and NaN compare by class. Every other value compares by bit pattern, so `0.0` and `-0.0` differ |
| `i32`, `lgl` | `-2147483648` (`INT_MIN`) | Exact integer equality |
| `str` | JSON null | Exact string equality |

A tier A pass means `case_id`, `call` and `seed` are equal, every node matches under this table,
the `names` trees match, and `messages` match in order. Each node's `attrs` match as a set keyed by
name, because R's `identical()` ignores attribute order and R does not keep one order. Progress
lines from `verbose = TRUE` embed memory use, which the oracle writes as `<memory> GB`.
`parity check --ignore-verbose-progress` drops them from both sides before comparing. It
recognises the table header and the three format strings that print memory use, from susieR's
`R/model_methods.R` at 4134b03, with either a figure or `<memory>` in the memory field.
`--ignore-message-prefix <text>` drops any other message by the start of its text.

## Versioning

A change to this format bumps `format_version`. Readers reject versions they do not know.
