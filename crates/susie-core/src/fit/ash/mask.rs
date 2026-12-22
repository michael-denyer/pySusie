//! SuSiE-ash slot classification, collision detection, and variable masking.
//!
//! Derived from: susieR 4134b03 `R/susie_utils.R` (`init_ash_fields`,
//! `init_ash_fields_filter_archived`, `update_ash_variance_components`,
//! `update_ash_variance_components_filter_archived`, `compute_ash_masking`, `get_purity`).

use super::Ash;
use crate::data::messages::{Error, na_condition, stop};
use crate::post::pip::pip_from_alpha;
use crate::rmath::mat::{Mat, MatRef};
use crate::rmath::ops::{r_max, r_min, which_max};
use crate::rmath::order::order_decreasing;
use crate::rmath::profile::OracleProfile;
use crate::rmath::reduce;
use crate::rmath::rfast::upper_tri;

/// A slot is active when its alpha row spans at least this much.
const ACTIVE_RANGE: f64 = 5e-5;
/// Purity below this makes a slot diffuse (case 1).
const DIFFUSE_PURITY: f64 = 0.1;
/// The coverage of the working credible set whose purity the classifier reads.
const CS_THRESHOLD: f64 = 0.9;
/// Purity at or above this lets a slot that never collided be confident (case 3).
const PURITY_THRESHOLD: f64 = 0.5;
/// A variable whose neighbourhood PIP exceeds this is masked.
const NEIGHBORHOOD_PIP_THRESHOLD: f64 = 0.4;
/// A variable whose protected PIP exceeds this is masked.
const PIP_THRESHOLD: f64 = 0.1;
/// `|r|` above this puts two variables in one LD neighbourhood.
pub(super) const LD_THRESHOLD: f64 = 0.5;
/// `|r|` above this between two active sentinels is a collision.
const COLLISION_THRESHOLD: f64 = 0.9;
/// `|r|` above this around a sentinel is the region an uncertain slot exposes.
const TIGHT_LD_THRESHOLD: f64 = 0.95;
/// The stable sweeps an uncertain slot waits before it exposes its region.
const DIFFUSE_ITER_COUNT: i64 = 2;
/// The sweeps after an exposure before the region is masked again, once.
const SECOND_CHANCE_WAIT: i64 = 3;
/// The sweeps a masked variable must be unwanted before it is unmasked.
const DELAYED_UNMASK_ITER: i64 = 2;

/// The case of a slot in the classifier: diffuse, uncertain or confident.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Case {
    Diffuse = 1,
    Uncertain = 2,
    Confident = 3,
}

/// What one masking step decides.
pub(crate) struct MaskStep {
    /// The confident effects, which mr.ash's residual has removed.
    pub(super) b_confident: Vec<f64>,
    /// The variables whose `theta` is held at 0.
    pub(super) mask: Vec<bool>,
}

/// The masking state susieR carries on the model between updates and removes at the end.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Masking {
    /// `ash_iter`, the count of updates.
    pub(super) iter: i64,
    /// `prev_case`: each slot's case at the last update, `None` before the first.
    prev_case: Vec<Option<Case>>,
    /// `prev_sentinel`: each slot's 0-based sentinel at the last update.
    prev_sentinel: Vec<Option<usize>>,
    ever_diffuse: Vec<i64>,
    diffuse_iter_count: Vec<i64>,
    masked: Vec<bool>,
    ever_unmasked: Vec<bool>,
    unmask_candidate_iters: Vec<i64>,
    force_exposed_iter: Vec<i64>,
    second_chance_used: Vec<bool>,
}

impl Masking {
    pub(crate) fn new(l: usize, p: usize) -> Masking {
        Masking {
            iter: 0,
            prev_case: vec![None; l],
            prev_sentinel: vec![None; l],
            ever_diffuse: vec![0; l],
            diffuse_iter_count: vec![0; l],
            masked: vec![false; p],
            ever_unmasked: vec![false; p],
            unmask_candidate_iters: vec![0; p],
            force_exposed_iter: vec![0; p],
            second_chance_used: vec![false; p],
        }
    }
}

struct ClassifiedSlots {
    b_confident: Vec<f64>,
    protected: Mat,
    force_unmask: Vec<bool>,
    force_mask: Vec<bool>,
    cases: Vec<Case>,
}

impl Ash<'_> {
    /// The purity of a slot: the smallest `|r|` among the variables of its working credible set,
    /// 1 for a set of one.
    fn purity<P: OracleProfile>(&self, a: &[f64]) -> Result<f64, Error> {
        let p = a.len();
        let order = order_decreasing(a);
        let sorted: Vec<f64> = order.iter().map(|&j| a[j]).collect();
        let size = reduce::cumsum::<P>(&sorted)
            .iter()
            .filter(|&&c| c <= CS_THRESHOLD)
            .count()
            + 1;
        let size = size.min(p);
        if size == 1 {
            return Ok(1.0);
        }
        let idx = &order[..size];
        let mut block = Mat::zeros(size, size);
        for (c, &j) in idx.iter().enumerate() {
            for (r, &i) in idx.iter().enumerate() {
                block.data_mut()[r + c * size] = self.corr(i, j);
            }
        }
        let purity = r_min(&upper_tri(block.as_ref()));
        if purity.is_nan() {
            // get_purity stops on NaN; the "ash" classifier's comparison stops on the NA.
            return Err(if self.archived {
                stop("get_purity returned NaN/NA. Check for constant columns or data issues.")
            } else {
                na_condition()
            });
        }
        Ok(purity)
    }

    /// Detect collisions: two active slots whose sentinels are in strong LD (`|r| > 0.9`).
    fn detect_collisions(
        &self,
        active: &[bool],
        sentinels: &[usize],
        m: &mut Masking,
    ) -> Vec<bool> {
        let l_count = active.len();
        let mut collision = vec![false; l_count];
        for l in (0..l_count).filter(|&l| active[l]) {
            if (0..l_count)
                .filter(|&o| o != l && active[o])
                .any(|o| self.corr(sentinels[l], sentinels[o]) > COLLISION_THRESHOLD)
            {
                collision[l] = true;
                m.ever_diffuse[l] += 1;
            }
        }
        collision
    }

    /// Expose variables in tight LD (`|r| > 0.95`) around an uncertain slot's sentinel once it
    /// has waited `DIFFUSE_ITER_COUNT` stable sweeps without using its second chance.
    fn expose_tight_ld(
        &self,
        l: usize,
        sentinel: usize,
        l_count: usize,
        m: &mut Masking,
        protected: &mut Mat,
        force_unmask: &mut [bool],
    ) {
        let mut newly = false;
        for (j, unmask) in force_unmask.iter_mut().enumerate() {
            if self.corr(sentinel, j) > TIGHT_LD_THRESHOLD && !m.second_chance_used[j] {
                if m.force_exposed_iter[j] == 0 {
                    m.force_exposed_iter[j] = m.iter;
                    newly = true;
                }
                protected.data_mut()[l + j * l_count] = 0.0;
                *unmask = true;
            }
        }
        if newly {
            m.diffuse_iter_count[l] = 0;
        }
    }

    /// Classify each slot as diffuse, uncertain, or confident, building `b_confident`, the
    /// protected alpha matrix, and force-mask / force-unmask flags.
    #[allow(clippy::too_many_arguments)]
    fn classify_slots(
        &self,
        rows: &[Vec<f64>],
        sentinels: &[usize],
        purity: &[f64],
        collision: &[bool],
        effect: impl Fn(usize, usize) -> f64,
        m: &mut Masking,
    ) -> ClassifiedSlots {
        let l_count = rows.len();
        let p = rows.first().map_or(0, Vec::len);
        let mut b_confident = vec![0.0; p];
        let mut protected = Mat::zeros(l_count, p);
        let mut force_unmask = vec![false; p];
        let mut force_mask = vec![false; p];
        let mut cases = Vec::with_capacity(l_count);

        for l in 0..l_count {
            let s = sentinels[l];
            // A sentinel that jumped out of tight LD restarts the wait of an uncertain slot.
            if let Some(prev) = m.prev_sentinel[l]
                && prev != s
                && self.corr(s, prev) < TIGHT_LD_THRESHOLD
            {
                m.diffuse_iter_count[l] = 0;
            }
            let confident = purity[l] >= PURITY_THRESHOLD && m.ever_diffuse[l] == 0;
            let case = if purity[l] < DIFFUSE_PURITY {
                m.diffuse_iter_count[l] = 0;
                let threshold = 5.0 / p as f64;
                for j in 0..p {
                    let moderate = self.corr(s, j) > LD_THRESHOLD;
                    if moderate || rows[l][j] > threshold {
                        protected.data_mut()[l + j * l_count] = rows[l][j];
                    }
                    force_mask[j] |= moderate;
                }
                Case::Diffuse
            } else if !confident {
                if collision[l] {
                    m.diffuse_iter_count[l] = 0;
                } else {
                    m.diffuse_iter_count[l] += 1;
                    for (j, &a) in rows[l].iter().enumerate() {
                        protected.data_mut()[l + j * l_count] = a;
                    }
                    if m.diffuse_iter_count[l] >= DIFFUSE_ITER_COUNT {
                        self.expose_tight_ld(l, s, l_count, m, &mut protected, &mut force_unmask);
                    }
                }
                Case::Uncertain
            } else {
                m.diffuse_iter_count[l] = 0;
                for j in 0..p {
                    protected.data_mut()[l + j * l_count] = rows[l][j];
                    b_confident[j] += effect(l, j);
                }
                Case::Confident
            };
            cases.push(case);
        }

        // A slot that flips between uncertain and confident becomes sticky-diffuse, and the
        // subtraction it just added is taken back.
        for (l, &case) in cases.iter().enumerate() {
            if matches!(
                (m.prev_case[l], case),
                (Some(Case::Uncertain), Case::Confident) | (Some(Case::Confident), Case::Uncertain)
            ) {
                m.ever_diffuse[l] += 1;
                if case == Case::Confident {
                    for (j, b) in b_confident.iter_mut().enumerate() {
                        *b -= effect(l, j);
                    }
                }
            }
        }

        ClassifiedSlots {
            b_confident,
            protected,
            force_unmask,
            force_mask,
            cases,
        }
    }

    /// Update the per-variable mask from protected PIPs, neighbourhood PIPs, delayed unmasking,
    /// and the single second-chance re-mask.
    fn update_variable_mask<P: OracleProfile>(
        &self,
        protected: MatRef<'_>,
        force_mask: &[bool],
        force_unmask: &[bool],
        m: &mut Masking,
    ) -> Vec<bool> {
        let p = protected.ncol();
        let pip = pip_from_alpha::<P>(protected);
        let mut masked = vec![false; p];
        for j in 0..p {
            // Row j of `LD_adj %*% pip`: reference dgemv adds the products in increasing k, and
            // a product with a 0 entry adds +0 to a sum that is not negative.
            let mut neighbourhood = 0.0;
            for &k in &self.cache.neighbours[j] {
                neighbourhood += pip[k];
            }
            let want = neighbourhood > NEIGHBORHOOD_PIP_THRESHOLD
                || pip[j] > PIP_THRESHOLD
                || force_mask[j];
            if want || !m.masked[j] {
                m.unmask_candidate_iters[j] = 0;
            } else {
                m.unmask_candidate_iters[j] += 1;
            }
            let ready = m.masked[j]
                && ((m.unmask_candidate_iters[j] >= DELAYED_UNMASK_ITER && !m.ever_unmasked[j])
                    || force_unmask[j]);
            if ready {
                m.ever_unmasked[j] = true;
            }
            masked[j] = (m.masked[j] || want) && !ready && !m.ever_unmasked[j];
            if m.force_exposed_iter[j] > 0
                && m.iter - m.force_exposed_iter[j] >= SECOND_CHANCE_WAIT
                && !m.second_chance_used[j]
            {
                m.second_chance_used[j] = true;
                m.force_exposed_iter[j] = 0;
                m.ever_unmasked[j] = false;
                masked[j] = true;
            }
        }
        m.masked.clone_from(&masked);
        masked
    }

    /// The masking step of `update_ash_variance_components`, or of `compute_ash_masking` for the
    /// archived masking.
    pub(crate) fn mask_step<P: OracleProfile>(
        &self,
        m: &mut Masking,
        alpha: MatRef<'_>,
        mu: MatRef<'_>,
        slot_weights: Option<&[f64]>,
    ) -> Result<MaskStep, Error> {
        let (l_count, p) = (alpha.nrow(), alpha.ncol());
        m.iter += 1;
        // The archived masking subtracts alpha * mu, the "ash" masking c_hat * alpha * mu.
        let weights = if self.archived { None } else { slot_weights };
        let effect = |l: usize, j: usize| match weights {
            Some(w) => w[l] * alpha.get(l, j) * mu.get(l, j),
            None => alpha.get(l, j) * mu.get(l, j),
        };
        let rows: Vec<Vec<f64>> = (0..l_count)
            .map(|l| (0..p).map(|j| alpha.get(l, j)).collect())
            .collect();
        let sentinels: Vec<usize> = rows.iter().map(|a| which_max(a).unwrap_or(0)).collect();
        let mut purity = Vec::with_capacity(l_count);
        let mut active = Vec::with_capacity(l_count);
        for a in &rows {
            active.push(r_max(a) - r_min(a) >= ACTIVE_RANGE);
            purity.push(self.purity::<P>(a)?);
        }

        let collision = self.detect_collisions(&active, &sentinels, m);
        let ClassifiedSlots {
            b_confident,
            protected,
            force_unmask,
            force_mask,
            cases,
        } = self.classify_slots(&rows, &sentinels, &purity, &collision, effect, m);

        m.prev_case = cases.into_iter().map(Some).collect();
        m.prev_sentinel = sentinels.into_iter().map(Some).collect();
        let mask =
            self.update_variable_mask::<P>(protected.as_ref(), &force_mask, &force_unmask, m);
        Ok(MaskStep { b_confident, mask })
    }
}

#[cfg(test)]
mod tests {
    use super::super::{AshCache, Source};
    use super::*;
    use crate::rmath::profile::Binary64 as Profile;

    /// Three variables in two LD blocks: 0 and 1 in tight LD, 2 alone.
    fn ash() -> Ash<'static> {
        let xcorr = Mat::from_vec(3, 3, vec![1.0, 0.97, 0.0, 0.97, 1.0, 0.0, 0.0, 0.0, 1.0])
            .expect("3 by 3");
        Ash::new(
            std::borrow::Cow::Owned(AshCache::new(xcorr, None)),
            Source::Ss {
                xtx: MatRef::new(0, 0, &[]).expect("empty"),
                xty: &[],
                yty: 0.0,
                n: 10.0,
            },
            false,
        )
    }

    fn matrix(rows: &[[f64; 3]]) -> Mat {
        let l = rows.len();
        let mut m = Mat::zeros(l, 3);
        for (i, row) in rows.iter().enumerate() {
            for (j, &v) in row.iter().enumerate() {
                m.data_mut()[i + j * l] = v;
            }
        }
        m
    }

    #[test]
    fn ash_classifies_diffuse_uncertain_and_confident_slots() {
        let ash = ash();
        // Slot 1 is spread over variables in no LD (purity 0), slot 2 over a tight pair
        // (purity 0.97), and slot 3 over the same pair.
        let alpha = matrix(&[[0.34, 0.0, 0.66], [0.5, 0.5, 0.0], [0.6, 0.4, 0.0]]);
        let mu = matrix(&[[1.0, 1.0, 1.0], [2.0, 2.0, 2.0], [3.0, 3.0, 3.0]]);
        let mut m = Masking::new(3, 3);
        let MaskStep {
            b_confident: b,
            mask,
        } = ash
            .mask_step::<Profile>(&mut m, alpha.as_ref(), mu.as_ref(), None)
            .expect("finite correlations");
        // Slots 2 and 3 share a sentinel, so both collide and neither can be confident.
        assert_eq!(
            m.prev_case,
            [
                Some(Case::Diffuse),
                Some(Case::Uncertain),
                Some(Case::Uncertain)
            ]
        );
        assert_eq!(b, [0.0, 0.0, 0.0]);
        assert_eq!(m.ever_diffuse, [0, 1, 1]);
        // Only the diffuse slot is protected: its sentinel's neighbourhood is masked.
        assert_eq!(mask, [false, false, true]);

        // Without the collision, the tight pair is confident and its mean is subtracted.
        let alpha = matrix(&[[0.34, 0.0, 0.66], [0.5, 0.5, 0.0]]);
        let mu = matrix(&[[1.0, 1.0, 1.0], [2.0, 2.0, 2.0]]);
        let mut m = Masking::new(2, 3);
        let MaskStep { b_confident: b, .. } = ash
            .mask_step::<Profile>(&mut m, alpha.as_ref(), mu.as_ref(), Some(&[1.0, 0.5]))
            .expect("finite correlations");
        assert_eq!(m.prev_case, [Some(Case::Diffuse), Some(Case::Confident)]);
        assert_eq!(b, [0.5, 0.5, 0.0]);
    }

    #[test]
    fn ash_reverses_the_subtraction_of_a_slot_that_oscillates() {
        let ash = ash();
        let alpha = matrix(&[[0.5, 0.5, 0.0]]);
        let mu = matrix(&[[2.0, 2.0, 2.0]]);
        let mut m = Masking::new(1, 3);
        m.prev_case = vec![Some(Case::Uncertain)];
        let MaskStep { b_confident: b, .. } = ash
            .mask_step::<Profile>(&mut m, alpha.as_ref(), mu.as_ref(), None)
            .expect("finite correlations");
        assert_eq!(m.prev_case, [Some(Case::Confident)]);
        assert_eq!(b, [0.0, 0.0, 0.0]);
        assert_eq!(m.ever_diffuse, [1]);
    }

    #[test]
    fn ash_marks_a_confident_slot_that_turns_uncertain() {
        let ash = ash();
        // Two slots confident at the last update now share a sentinel, so the collision makes
        // both uncertain, and the flip counts once more on top of it.
        let alpha = matrix(&[[0.5, 0.5, 0.0], [0.6, 0.4, 0.0]]);
        let mu = matrix(&[[2.0, 2.0, 2.0], [3.0, 3.0, 3.0]]);
        let mut m = Masking::new(2, 3);
        m.prev_case = vec![Some(Case::Confident); 2];
        let MaskStep { b_confident: b, .. } = ash
            .mask_step::<Profile>(&mut m, alpha.as_ref(), mu.as_ref(), None)
            .expect("finite correlations");
        assert_eq!(m.prev_case, [Some(Case::Uncertain); 2]);
        assert_eq!(b, [0.0, 0.0, 0.0]);
        assert_eq!(m.ever_diffuse, [2, 2]);
    }
}
