//! Stored credible sets, shared by post-processing and warm starts.
//!
//! Derived from: susieR 2.0.0 `R/susie_get_functions.R` (`susie_get_cs`).

/// One credible set.
#[derive(Clone, Debug, PartialEq)]
pub struct CredibleSet {
    /// The effect it came from; susieR names it `L<effect + 1>`.
    pub effect: usize,
    /// Its variables, ascending.
    pub variables: Vec<usize>,
    /// The sum of the effect's alpha over `variables`, susieR's claimed coverage.
    pub coverage: f64,
    /// Minimum, mean and median absolute (or squared) correlation, when X or Xcorr was given.
    pub purity: Option<[f64; 3]>,
}

/// The result of `susie_get_cs`, sets in susieR's output order.
#[derive(Clone, Debug, PartialEq)]
pub struct CredibleSets {
    pub sets: Vec<CredibleSet>,
    pub requested_coverage: f64,
    /// Whether purity holds squared correlations, which changes susieR's column names.
    pub squared: bool,
}

impl CredibleSets {
    /// `sets$cs_index`, which susieR returns only for sets that carry purity.
    pub fn cs_index(&self) -> Option<Vec<usize>> {
        match self.sets.first() {
            Some(s) if s.purity.is_some() => Some(self.sets.iter().map(|s| s.effect).collect()),
            _ => None,
        }
    }
}
