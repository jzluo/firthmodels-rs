use std::fmt;
use std::sync::Arc;

use faer::linalg::matmul::matmul;
use faer::{Accum, ColMut, ColRef, Mat, MatMut, MatRef, Par};
use fearless_simd::{Level, Simd, dispatch};

use crate::inference::{Estimate, LrtResult, ProfileBound, ProfileOptions, Tail};
use crate::linalg::{
    CholeskySummary, MatrixScratch, cholesky_factor_logdet, cholesky_inverse_logdet,
    normalized_qr_pivots, pivoted_cholesky_inverse_logdet, quadratic_form_rows, rows_mul,
    weighted_gram,
};
use crate::simd::{axpy, dot, exp_shifted};
use crate::solver::{FitStatus, IterationQuantities, NewtonOptions, Objective, newton_raphson};
use crate::sum::CompensatedSum;
use crate::validation::{
    validate_feature_count, validate_finite_features, validate_nonnegative_weights,
    validate_optional_vector, validate_penalty_weight, validate_times, validate_vector,
};
use crate::{Error, MatrixView, Result};

/// Calls `$f::<_, K>(simd, ...)` for `K = $k` inside `dispatch!` when the feature count `$k` is at
/// most 16. Otherwise, the macro evaluates `$fallback`. The running sums in `$f` are arrays of
/// length `K` that the compiler keeps in registers.
macro_rules! with_const_k {
    ($k:expr, $f:ident($($arg:expr),* $(,)?), $fallback:expr $(,)?) => {
        with_const_k!(
            @arms ($k) $f ($($arg),*) ($fallback) 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16
        )
    };
    (@arms ($k:expr) $f:ident $args:tt ($fallback:expr) $($n:literal)*) => {
        match $k {
            $($n => dispatch!(Level::new(), simd => with_const_k!(@call $f $n simd $args)),)*
            _ => $fallback,
        }
    };
    (@call $f:ident $n:literal $simd:ident ($($arg:expr),*)) => {
        $f::<_, $n>($simd, $($arg),*)
    };
}

/// Options for fitting a Cox proportional hazards model.
///
/// The [`Default`] implementation uses Firth's penalty (`penalty_weight = 0.5`) with
/// `max_iterations = 50`, `max_step = 5.0`, `max_half_steps = 5`,
/// `gradient_tolerance = 1e-4`, `step_tolerance = 1e-6`, and `decrement_tolerance = 0.0`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CoxOptions {
    /// Weight of the Jeffreys-prior penalty term. Defaults to `0.5` for Firth's penalty; set to
    /// `0.0` for an unpenalized Cox partial likelihood fit.
    pub penalty_weight: f64,
    pub solver: NewtonOptions,
}

impl Default for CoxOptions {
    fn default() -> Self {
        Self {
            penalty_weight: 0.5,
            solver: NewtonOptions {
                max_iterations: 50,
                max_step: 5.0,
                max_half_steps: 5,
                gradient_tolerance: 1e-4,
                step_tolerance: 1e-6,
                decrement_tolerance: 0.0,
            },
        }
    }
}

/// Prepared survival data for Cox regression, sorted and grouped once for reuse across
/// [`model`](Self::model) calls.
///
/// Rows censored strictly before the earliest event time are dropped because they do not enter any
/// risk set. Retained rows are stored in descending time order, preserving input order among ties.
/// Accessors such as [`nrows`](Self::nrows), [`time`](Self::time), and [`event`](Self::event)
/// reflect only the retained rows.
///
/// Cloning is cheap and shares the underlying data.
#[derive(Clone)]
pub struct CoxData {
    inner: Arc<CoxPrecomputed>,
}

impl CoxData {
    /// Validates the data, sorts it by descending time, and groups tied times by exact
    /// floating-point equality.
    ///
    /// `time` is the nonnegative event or censoring time for each sample, and `event` is `true`
    /// for observed events and `false` for right-censored observations.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidDimensions`] for fewer than two samples or mismatched lengths, or
    /// [`Error::InvalidInput`] for non-finite features, negative or non-finite times, or data with
    /// no events.
    pub fn new(features: MatrixView, time: &[f64], event: &[bool]) -> Result<Self> {
        validate_finite_features(features)?;
        validate_survival_data(features.nrows(), event, time)?;
        Ok(Self {
            inner: Arc::new(CoxPrecomputed::from_data(features, time, event)),
        })
    }

    /// Creates a Cox proportional hazards model for this data.
    ///
    /// Defaults to unit weights, zero offsets, zero starting parameters, and
    /// [`CoxOptions::default()`]; configure them with [`sample_weight`](CoxModel::sample_weight),
    /// [`offset`](CoxModel::offset), [`initial_parameters`](CoxModel::initial_parameters), and
    /// [`options`](CoxModel::options).
    pub fn model(&self) -> CoxModel<'_> {
        CoxModel {
            data: self,
            sample_weight: None,
            offset: None,
            initial_parameters: None,
            options: CoxOptions::default(),
        }
    }

    /// Returns the features of the retained rows in row-major order.
    ///
    /// Because `CoxData` centers each column internally and adds the center back here, returned
    /// values can differ slightly from the original inputs due to floating-point rounding.
    #[must_use]
    pub fn features_row_major(&self) -> Vec<f64> {
        let data = &self.inner;
        data.x
            .iter()
            .zip(data.feature_centers.iter().cycle())
            .map(|(&centered, &center)| centered + center)
            .collect()
    }

    /// Returns the number of stored rows.
    #[must_use]
    pub fn nrows(&self) -> usize {
        self.inner.n_samples()
    }

    #[must_use]
    pub fn n_features(&self) -> usize {
        self.inner.n_features()
    }

    /// Returns the times of the stored rows.
    #[must_use]
    pub fn time(&self) -> &[f64] {
        &self.inner.time
    }

    /// Returns the event indicators of the stored rows.
    #[must_use]
    pub fn event(&self) -> &[bool] {
        &self.inner.event
    }
}

// A derived `Debug` implementation would print every row of the sorted data.
impl fmt::Debug for CoxData {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CoxData")
            .field("retained_rows", &self.inner.n_samples())
            .field("n_features", &self.inner.n_features())
            .finish_non_exhaustive()
    }
}

/// Unfitted Cox proportional hazards model created by [`CoxData::model`].
#[derive(Clone, Copy)]
#[must_use = "call `fit` to fit the model"]
pub struct CoxModel<'a> {
    data: &'a CoxData,
    sample_weight: Option<&'a [f64]>,
    offset: Option<&'a [f64]>,
    initial_parameters: Option<&'a [f64]>,
    options: CoxOptions,
}

impl<'a> CoxModel<'a> {
    /// Sets nonnegative frequency weights, one per original input row.
    ///
    /// An integer weight `m` produces the same estimates, standard errors, likelihood ratio tests,
    /// and profile intervals as `m` identical copies of that row, and a weight of `0.0` excludes
    /// the row from all risk sets.
    pub fn sample_weight(mut self, sample_weight: &'a [f64]) -> Self {
        self.sample_weight = Some(sample_weight);
        self
    }

    /// Sets per-row offsets (one per original input row) added to the linear predictor
    /// (`X @ beta + offset`).
    pub fn offset(mut self, offset: &'a [f64]) -> Self {
        self.offset = Some(offset);
        self
    }

    /// Sets starting coefficient values for the Newton-Raphson solver instead of zeros.
    ///
    /// Entries must match the order of [`CoxFit::coefficients`].
    pub fn initial_parameters(mut self, initial_parameters: &'a [f64]) -> Self {
        self.initial_parameters = Some(initial_parameters);
        self
    }

    pub fn options(mut self, options: CoxOptions) -> Self {
        self.options = options;
        self
    }

    /// Fits the Cox proportional hazards model using the Breslow approximation for tied event
    /// times (grouped by exact equality in [`CoxData::new`]).
    ///
    /// Non-convergence is reported through [`CoxFit::status`] rather than returned as an error.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidDimensions`] if `sample_weight` or `offset` does not have one entry
    /// per original input row, or if `initial_parameters` does not have one entry per feature.
    /// Returns [`Error::InvalidInput`] if an option is out of range, if any weight is negative or
    /// non-finite, if any offset or initial parameter is non-finite, or if there are no
    /// positive-weight events. Returns [`Error::RankDeficient`] when a linear combination of the
    /// feature columns is constant over the positive-weight rows (for example, a full set of
    /// indicator columns summing to one), since the partial likelihood does not identify such
    /// directions. Returns a numerical error if factorization fails at the starting coefficients
    /// or while computing a Newton step.
    pub fn fit(self) -> Result<CoxFit> {
        let options = self.options;
        options.solver.validate()?;
        validate_penalty_weight(options.penalty_weight)?;

        let data = &*self.data.inner;
        let beta_start = validate_optional_vector(
            self.initial_parameters,
            data.n_features(),
            0.0,
            "initial_parameters",
        )?;
        let inputs = CaseInputs::new(data, self.sample_weight, self.offset)?;
        let mut objective = CoxObjective::new(data, &inputs, options.penalty_weight);
        let result = newton_raphson(options.solver, beta_start, &mut objective)?;
        let estimate = Estimate::new(result);

        // The solver's last evaluation is at the accepted beta unless step halving failed.
        let pass = &mut objective.workspace.pass;
        if pass.beta != estimate.beta {
            risk_set_pass(data, &inputs, &estimate.beta, pass);
        }
        let (unique_times, log_cumulative_baseline_hazard) = baseline_hazard(data, &inputs, pass);
        let cumulative_baseline_hazard: Vec<f64> = log_cumulative_baseline_hazard
            .iter()
            .map(|&value| value.exp())
            .collect();
        let baseline_survival: Vec<f64> = cumulative_baseline_hazard
            .iter()
            .map(|&value| (-value).exp())
            .collect();

        Ok(CoxFit {
            estimate,
            unique_times,
            log_cumulative_baseline_hazard,
            cumulative_baseline_hazard,
            baseline_survival,
            data: self.data.clone(),
            inputs,
            options,
        })
    }
}

// A derived `Debug` implementation would print every row of the weights and offsets.
impl fmt::Debug for CoxModel<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CoxModel")
            .field("data", self.data)
            .field("sample_weight_len", &self.sample_weight.map(<[f64]>::len))
            .field("offset_len", &self.offset.map(<[f64]>::len))
            .field(
                "initial_parameters_len",
                &self.initial_parameters.map(<[f64]>::len),
            )
            .field("options", &self.options)
            .finish_non_exhaustive()
    }
}

/// Fitted Cox proportional hazards model returned by [`CoxModel::fit`].
///
/// Non-converged fits are returned with a non-converged [`status`](Self::status) instead of an
/// error. When a fit did not converge or its Fisher information is singular,
/// [`covariance`](Self::covariance) is `None` and Wald standard errors and p-values are `NaN`.
pub struct CoxFit {
    estimate: Estimate,
    unique_times: Vec<f64>,
    log_cumulative_baseline_hazard: Vec<f64>,
    cumulative_baseline_hazard: Vec<f64>,
    baseline_survival: Vec<f64>,
    // saved data for likelihood ratio tests and profile CIs
    data: CoxData,
    inputs: CaseInputs,
    options: CoxOptions,
}

// A derived `Debug` implementation would print the baseline hazard at every event time.
impl fmt::Debug for CoxFit {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CoxFit")
            .field("coefficients", &self.estimate.beta)
            .field("standard_errors", &self.estimate.standard_errors)
            .field("log_likelihood", &self.estimate.log_likelihood)
            .field("newton_decrement", &self.estimate.newton_decrement)
            .field("status", &self.estimate.status)
            .field("iterations", &self.estimate.iterations)
            .field("data", &self.data)
            .finish_non_exhaustive()
    }
}

impl CoxFit {
    fn objective(&self) -> CoxObjective<'_> {
        CoxObjective::new(&self.data.inner, &self.inputs, self.options.penalty_weight)
    }

    /// Returns the prepared data used for this fit.
    ///
    /// To rebuild the fit later, construct a new [`CoxData`] from its retained rows and fit with
    /// [`sample_weight`](Self::sample_weight), [`offset`](Self::offset), and
    /// [`options`](Self::options) (the refit reproduces the same coefficients up to floating-point
    /// rounding). Because `sample_weight` and `offset` are aligned with the retained rows rather
    /// than the original input rows, do not pass them back to `self.data().model()`.
    #[must_use]
    pub fn data(&self) -> &CoxData {
        &self.data
    }

    /// Returns the weight of each retained row in [`data`](Self::data), or `None` if no sample
    /// weights were set.
    #[must_use]
    pub fn sample_weight(&self) -> Option<&[f64]> {
        self.inputs.sample_weight.as_deref()
    }

    /// Returns the offset of each retained row in [`data`](Self::data), or `None` if no offsets
    /// were set.
    #[must_use]
    pub fn offset(&self) -> Option<&[f64]> {
        self.inputs.offset.as_deref()
    }

    #[must_use]
    pub fn options(&self) -> CoxOptions {
        self.options
    }

    #[must_use]
    pub fn coefficients(&self) -> &[f64] {
        &self.estimate.beta
    }

    /// Penalized Breslow partial log-likelihood at the fitted coefficients (equals the unpenalized
    /// partial log-likelihood when `penalty_weight` is `0.0`).
    #[must_use]
    pub fn log_likelihood(&self) -> f64 {
        self.estimate.log_likelihood
    }

    /// Standard errors from the inverse Fisher information at the penalized estimate.
    #[must_use]
    pub fn standard_errors(&self) -> &[f64] {
        &self.estimate.standard_errors
    }

    /// Returns the inverse Fisher information at the penalized estimate in row-major order.
    ///
    /// Rows and columns are in the order of [`coefficients`](Self::coefficients). The result is
    /// `None` if the fit did not converge or if the information is singular.
    #[must_use]
    pub fn covariance(&self) -> Option<&[f64]> {
        self.estimate.covariance.as_deref()
    }

    /// Two-sided Wald p-values for all [`coefficients`](Self::coefficients), or `NaN` if the fit
    /// did not converge or the Fisher information is singular.
    #[must_use]
    pub fn p_values(&self) -> &[f64] {
        &self.estimate.p_values
    }

    /// Base-10 logs of the Wald p-values. The logs are finite even where `p_values` underflow to
    /// zero.
    #[must_use]
    pub fn log10_p_values(&self) -> Vec<f64> {
        self.estimate.log10_p_values()
    }

    #[must_use]
    pub fn iterations(&self) -> usize {
        self.estimate.iterations
    }

    #[must_use]
    pub fn status(&self) -> FitStatus {
        self.estimate.status
    }

    /// Newton decrement `sqrt(U' I^-1 U)` at the final iterate, where `U` is the modified score
    /// and `I` is the Fisher information (equivalently, the length of the Fisher-scoring step
    /// `I^-1 U` in Wald standard-error units).
    ///
    /// Populated even when [`status`](Self::status) is not [`FitStatus::Converged`]. Returns
    /// `None` if `I` is not positive definite, has lost precision to cancellation, or if `U` is
    /// not finite.
    #[must_use]
    pub fn newton_decrement(&self) -> Option<f64> {
        self.estimate.newton_decrement
    }

    /// Unique event times in ascending order.
    #[must_use]
    pub fn unique_times(&self) -> &[f64] {
        &self.unique_times
    }

    /// Breslow cumulative baseline hazard at each unique event time. The baseline is a sample whose
    /// features and offset are all zero.
    #[must_use]
    pub fn cumulative_baseline_hazard(&self) -> &[f64] {
        &self.cumulative_baseline_hazard
    }

    /// Returns the natural logs of [`cumulative_baseline_hazard`](Self::cumulative_baseline_hazard).
    /// The logs stay finite when the hazard underflows to zero or overflows to infinity.
    #[must_use]
    pub fn log_cumulative_baseline_hazard(&self) -> &[f64] {
        &self.log_cumulative_baseline_hazard
    }

    /// Baseline survival function `exp(-cumulative_baseline_hazard)` at each unique event time.
    #[must_use]
    pub fn baseline_survival(&self) -> &[f64] {
        &self.baseline_survival
    }

    /// Computes `X @ coefficients + offset` (log relative hazard) for each row.
    ///
    /// # Errors
    ///
    /// Returns `InvalidDimensions` for mismatched shapes and `InvalidInput` for non-finite values.
    pub fn linear_predictor(
        &self,
        features: MatrixView,
        offset: Option<&[f64]>,
    ) -> Result<Vec<f64>> {
        let nrows = features.nrows();
        let n_features = self.estimate.beta.len();
        validate_feature_count(features, n_features)?;
        validate_finite_features(features)?;
        let offset = validate_optional_vector(offset, nrows, 0.0, "offset")?;

        Ok((0..nrows)
            .map(|i| {
                (0..n_features)
                    .map(|j| features.at(i, j) * self.estimate.beta[j])
                    .sum::<f64>()
                    + offset[i]
            })
            .collect())
    }

    /// Computes Harrell's concordance index (C-index) using [`Self::linear_predictor`] as the risk
    /// score.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidDimensions`] for mismatched shapes and [`Error::InvalidInput`] for
    /// non-finite values or negative times.
    pub fn concordance(
        &self,
        features: MatrixView,
        time: &[f64],
        event: &[bool],
        offset: Option<&[f64]>,
    ) -> Result<f64> {
        let risk = self.linear_predictor(features, offset)?;
        concordance_index(time, event, &risk)
    }

    /// Predicts cumulative hazard curves at [`Self::unique_times`].
    ///
    /// Returns one row-major buffer with a row per sample and a column per unique time. The value
    /// for row `i` at time `j` is at index `i * unique_times().len() + j`.
    ///
    /// # Errors
    ///
    /// Returns the same errors as [`Self::linear_predictor`].
    pub fn predict_cumulative_hazard(
        &self,
        features: MatrixView,
        offset: Option<&[f64]>,
    ) -> Result<Vec<f64>> {
        let eta = self.linear_predictor(features, offset)?;
        let times = self.log_cumulative_baseline_hazard.len();
        let mut hazard = Vec::with_capacity(eta.len() * times);
        for eta in eta {
            hazard.extend(
                self.log_cumulative_baseline_hazard
                    .iter()
                    .map(|&log_baseline| (log_baseline + eta).exp()),
            );
        }
        Ok(hazard)
    }

    /// Predicts survival curves at [`Self::unique_times`]. The buffer has the same layout as
    /// [`Self::predict_cumulative_hazard`].
    ///
    /// # Errors
    ///
    /// Returns the same errors as [`Self::linear_predictor`].
    pub fn predict_survival(
        &self,
        features: MatrixView,
        offset: Option<&[f64]>,
    ) -> Result<Vec<f64>> {
        let mut survival = self.predict_cumulative_hazard(features, offset)?;
        for value in &mut survival {
            *value = (-*value).exp();
        }
        Ok(survival)
    }

    /// Wald confidence intervals for all coefficients.
    ///
    /// # Errors
    ///
    /// Returns `InvalidInput` if `alpha` is outside the open interval (0, 1).
    pub fn wald_confidence_intervals(&self, alpha: f64) -> Result<Vec<[f64; 2]>> {
        self.estimate.wald_confidence_intervals(alpha)
    }

    /// Penalized likelihood ratio test that the coefficients at `indices` are all zero, with
    /// `indices.len()` degrees of freedom.
    ///
    /// The test refits the model with those coefficients fixed to zero while keeping the
    /// full-model penalty term.
    ///
    /// When `warm_start` is `false`, the free coefficients start at zero. When `warm_start` is
    /// `true`, they start at their conditional mean given that the fixed coefficients are zero,
    /// treating the full estimate `beta` as normal with covariance `C`
    /// ([`covariance`](Self::covariance)): `beta_F - C_FS C_SS^-1 beta_S`, where `S` is `indices`
    /// and `F` is the remaining positions. For a single tested coefficient `j`, each free
    /// coefficient `f` starts at `beta_f - beta_j C_fj / C_jj`. Equivalently, this is one Newton
    /// step from the full estimate under a quadratic approximation to the penalized
    /// log-likelihood, updating only the free coefficients after setting `S` to zero.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidInput`] if `indices` is empty, contains duplicates, or has an index
    /// out of bounds. Non-convergence of the full or constrained fit is not an error; it is
    /// reported via [`LrtResult::status`].
    pub fn likelihood_ratio_test(&self, indices: &[usize], warm_start: bool) -> Result<LrtResult> {
        self.estimate
            .likelihood_ratio_test(indices, warm_start, self.options.solver, || {
                self.objective()
            })
    }

    /// Computes one bound of a profile-likelihood confidence interval using the Venzon-Moolgavkar
    /// (1988) algorithm.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidInput`] if `index`, `alpha`, or a field of `options` is out of
    /// range. Non-convergence of the full fit or the profile iteration, as well as evaluation or
    /// linear-solve failures, are reported via [`ProfileBound::status`] rather than returned as
    /// errors.
    pub fn profile_confidence_bound(
        &self,
        index: usize,
        tail: Tail,
        alpha: f64,
        options: ProfileOptions,
    ) -> Result<ProfileBound> {
        let mut objective = self.objective();
        self.estimate
            .profile_bound(index, tail, alpha, options, |beta| objective.evaluate(beta))
    }

    /// Returns both profile-likelihood confidence bounds for a parameter as `[lower, upper]`.
    ///
    /// # Errors
    ///
    /// Returns the same errors as [`profile_confidence_bound`](Self::profile_confidence_bound).
    pub fn profile_confidence_interval(
        &self,
        index: usize,
        alpha: f64,
        options: ProfileOptions,
    ) -> Result<[ProfileBound; 2]> {
        let mut objective = self.objective();
        self.estimate
            .profile_interval(index, alpha, options, |beta| objective.evaluate(beta))
    }
}

/// Computes Harrell's concordance index (C-index).
///
/// # Errors
///
/// Returns `InvalidDimensions` if the slices have different lengths, or `InvalidInput`
/// for a negative or non-finite time or a non-finite risk score.
#[expect(clippy::float_cmp)]
pub fn concordance_index(time: &[f64], event: &[bool], risk: &[f64]) -> Result<f64> {
    let n = time.len();
    if event.len() != n || risk.len() != n {
        return Err(Error::InvalidDimensions(format!(
            "time, event, and risk must have equal lengths, got {}, {}, and {}",
            time.len(),
            event.len(),
            risk.len()
        )));
    }
    validate_times(time)?;
    if risk.iter().any(|value| !value.is_finite()) {
        return Err(Error::InvalidInput("risk must be finite".into()));
    }

    // Rank the risks so that equal risks have equal ranks. -0.0 and 0.0 are ties.
    let mut distinct_risks = risk.to_vec();
    distinct_risks.sort_by(f64::total_cmp);
    distinct_risks.dedup();
    let rank: Vec<usize> = risk
        .iter()
        .map(|&value| distinct_risks.partition_point(|&other| other < value))
        .collect();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| time[b].total_cmp(&time[a]));

    // Go through the times from latest to earliest so that `seen` holds the ranks of all rows with
    // later times. Each event forms a pair with every row in `seen`. The pair is concordant if the
    // event has the higher risk, a tie if the risks are equal, and discordant otherwise.
    let mut seen = RankCounts::new(distinct_risks.len());
    let (mut concordant, mut discordant, mut tied) = (0_usize, 0_usize, 0_usize);
    for block in order.chunk_by(|&a, &b| time[a] == time[b]) {
        // Add the censored rows at this time first so that the events at this time pair with them.
        // Events at the same time do not pair with each other.
        for &i in block.iter().filter(|&&i| !event[i]) {
            seen.insert(rank[i]);
        }
        for &i in block.iter().filter(|&&i| event[i]) {
            let below = seen.below(rank[i]);
            let at = seen.counts[rank[i]];
            concordant += below;
            tied += at;
            discordant += seen.total - below - at;
        }
        for &i in block.iter().filter(|&&i| event[i]) {
            seen.insert(rank[i]);
        }
    }

    let total = concordant + discordant + tied;
    if total == 0 {
        return Ok(0.5);
    }
    Ok((concordant as f64 + 0.5 * tied as f64) / total as f64)
}

/// Counts of inserted risk ranks. A Fenwick tree gives the count below a rank in O(log n).
struct RankCounts {
    tree: Vec<usize>,
    counts: Vec<usize>,
    total: usize,
}

impl RankCounts {
    fn new(n_ranks: usize) -> Self {
        Self {
            tree: vec![0; n_ranks + 1],
            counts: vec![0; n_ranks],
            total: 0,
        }
    }

    fn insert(&mut self, rank: usize) {
        self.counts[rank] += 1;
        self.total += 1;
        let mut i = rank + 1;
        while i < self.tree.len() {
            self.tree[i] += 1;
            // `i & i.wrapping_neg()` is the lowest set bit of `i`.
            i += i & i.wrapping_neg();
        }
    }

    /// Number of inserted ranks below `rank`.
    fn below(&self, rank: usize) -> usize {
        let mut sum = 0;
        let mut i = rank;
        while i > 0 {
            sum += self.tree[i];
            i -= i & i.wrapping_neg();
        }
        sum
    }
}

/// Computes the Breslow cumulative baseline hazard from a risk-set pass at the fitted coefficients.
///
/// Returns the unique event times in ascending order and the log cumulative
/// baseline hazard at each of those times.
fn baseline_hazard(
    data: &CoxPrecomputed,
    inputs: &CaseInputs,
    pass: &RiskSetPass,
) -> (Vec<f64>, Vec<f64>) {
    let center_linear_predictor: f64 = pass
        .beta
        .iter()
        .zip(&data.feature_centers)
        .map(|(coefficient, center)| coefficient * center)
        .sum();

    // The blocks are in descending time order.
    let mut unique_times: Vec<f64> = inputs
        .event_block_ends
        .iter()
        .map(|&end| data.time[end - 1])
        .collect();
    let mut log_hazard: Vec<f64> = inputs
        .event_block_weights
        .iter()
        .zip(&pass.log_s0)
        .map(|(event_weight, log_s0)| event_weight.ln() - log_s0 - center_linear_predictor)
        .collect();
    unique_times.reverse();
    log_hazard.reverse();

    // The log cumulative hazard is the prefix log-sum-exp of the log hazard increments. `sum` is
    // the prefix sum of `exp(increment - max)`, where `max` is the running maximum, rescaled
    // whenever `max` grows. Because `exp` and `ln` never depend on the previous `ln` result, the
    // CPU can overlap consecutive steps. Increments of negative infinity contribute nothing.
    let mut log_cumulative_hazard = log_hazard;
    let mut max = f64::NEG_INFINITY;
    let mut sum = 0.0;
    for value in &mut log_cumulative_hazard {
        if *value > max {
            sum = sum * (max - *value).exp() + 1.0;
            max = *value;
        } else if *value > f64::NEG_INFINITY {
            sum += (*value - max).exp();
        }
        *value = max + sum.ln();
    }

    (unique_times, log_cumulative_hazard)
}

/// Precomputed data for Cox likelihood evaluation.
struct CoxPrecomputed {
    /// Centered feature matrix sorted by time descending, row-major `(n_samples, n_features)`.
    x: Vec<f64>,
    /// Center (median) subtracted from each feature column.
    feature_centers: Vec<f64>,
    n_features: usize,
    /// Observed times, sorted descending.
    time: Vec<f64>,
    /// Event indicators in the order of `time`.
    event: Vec<bool>,
    /// Input row of each sorted sample.
    order: Vec<usize>,
    /// Number of input rows, including the rows censored before the earliest event.
    n_input_rows: usize,
    /// End index (exclusive) of each time block in the sorted arrays.
    block_ends: Vec<usize>,
}

const MAX_CENTER_SAMPLES: usize = 1024;

/// Returns the median of each column of `features` over at most `MAX_CENTER_SAMPLES` of the rows in
/// `rows`. The sampled rows are evenly spaced in `rows`.
fn sampled_column_centers(features: MatrixView, rows: &[usize]) -> Vec<f64> {
    let active_rows = rows.len();
    let n_features = features.ncols();
    let sample_count = active_rows.min(MAX_CENTER_SAMPLES);
    let mut sample = vec![0.0; sample_count];
    let sample_intervals = sample_count.saturating_sub(1).max(1);
    let last_row = active_rows - 1;

    (0..n_features)
        .map(|column| {
            for (sample_index, value) in sample.iter_mut().enumerate() {
                let row = sample_index * last_row / sample_intervals;
                *value = features.at(rows[row], column);
            }
            let (_, median, _) = sample.select_nth_unstable_by(sample_count / 2, f64::total_cmp);
            *median
        })
        .collect()
}

impl CoxPrecomputed {
    /// Sorts the samples by descending time and groups the samples with exactly equal times into
    /// blocks.
    ///
    /// Times that differ only by rounding error, such as `1.0` and `1.0 + 1e-15`, are in
    /// different blocks unless the user rounds them before fitting.
    ///
    /// The inputs must pass `validate_survival_data`.
    #[expect(clippy::float_cmp)]
    // Keep setup out of the hot fit path; benchmark before changing this boundary.
    #[inline(never)]
    fn from_data(x: MatrixView, time: &[f64], event: &[bool]) -> Self {
        let n = x.nrows();
        let k = x.ncols();

        // Tied samples stay in input order because `sort_by` is stable.
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by(|&a, &b| {
            time[b]
                .partial_cmp(&time[a])
                .expect("validated times are finite and comparable")
        });
        let mut time_sorted: Vec<f64> = order.iter().map(|&i| time[i]).collect();
        let mut event_sorted: Vec<bool> = order.iter().map(|&i| event[i]).collect();

        let mut block_ends = Vec::new();
        for i in 1..n {
            if time_sorted[i] != time_sorted[i - 1] {
                block_ends.push(i);
            }
        }
        block_ends.push(n);

        let last_event_row = event_sorted
            .iter()
            .rposition(|&value| value)
            .expect("validated data contains an event");
        let risk_set_rows = block_ends
            .iter()
            .copied()
            .find(|&end| end > last_event_row)
            .expect("the final block contains the final event");

        // Samples censored before the earliest event time do not enter any event's risk set,
        // whereas samples censored at the earliest event time do.
        let n = risk_set_rows;
        order.truncate(n);
        time_sorted.truncate(n);
        event_sorted.truncate(n);
        block_ends.retain(|&end| end <= n);

        let feature_centers = sampled_column_centers(x, &order);
        let mut x_sorted = vec![0.0; n * k];
        for (row, &source) in x_sorted.chunks_exact_mut(k).zip(&order) {
            if let Some(input) = x.contiguous_row(source) {
                for ((value, &feature), &center) in row.iter_mut().zip(input).zip(&feature_centers)
                {
                    *value = feature - center;
                }
            } else {
                for (column, (value, &center)) in row.iter_mut().zip(&feature_centers).enumerate() {
                    *value = x.at(source, column) - center;
                }
            }
        }

        Self {
            x: x_sorted,
            feature_centers,
            n_features: k,
            time: time_sorted,
            event: event_sorted,
            order,
            n_input_rows: x.nrows(),
            block_ends,
        }
    }

    fn n_samples(&self) -> usize {
        self.time.len()
    }

    fn n_features(&self) -> usize {
        self.n_features
    }

    /// Feature row of the `i`-th sample in descending time order.
    fn row(&self, i: usize) -> &[f64] {
        &self.x[i * self.n_features..(i + 1) * self.n_features]
    }
}

/// Weights, offsets, and weighted event sums for one fit.
struct CaseInputs {
    /// The weight of each sorted sample, or `None` when the fit has no weights.
    sample_weight: Option<Vec<f64>>,
    /// The offset of each sorted sample, or `None` when the fit has no offsets.
    offset: Option<Vec<f64>>,
    /// `offset + ln(weight)` for each sorted sample, or `None` when the fit has neither weights nor
    /// offsets. A zero weight gives negative infinity.
    eta_shift: Option<Vec<f64>>,
    /// Exclusive end index in the sorted arrays of each time block with positive event weight
    /// (the event blocks).
    event_block_ends: Vec<usize>,
    /// Summed event weight in each event block.
    event_block_weights: Vec<f64>,
    /// Weighted sum of the centered features over all events.
    event_feature_totals: Vec<f64>,
    /// Weighted sum of the offsets over all events.
    event_offset_total: f64,
}

impl CaseInputs {
    /// Checks the weights and offsets of the input rows and arranges them in the order of `data`.
    fn new(
        data: &CoxPrecomputed,
        sample_weight: Option<&[f64]>,
        offset: Option<&[f64]>,
    ) -> Result<Self> {
        if let Some(sample_weight) = sample_weight {
            validate_vector(sample_weight, data.n_input_rows, "sample_weight")?;
            validate_nonnegative_weights(sample_weight)?;
        }
        if let Some(offset) = offset {
            validate_vector(offset, data.n_input_rows, "offset")?;
        }
        let sorted =
            |values: &[f64]| -> Vec<f64> { data.order.iter().map(|&row| values[row]).collect() };
        let sample_weight = sample_weight.map(sorted);
        let offset = offset.map(sorted);
        // Constant closures let the compiler drop the row lookups and multiplications from the
        // unweighted sums.
        let mut inputs = if sample_weight.is_none() && offset.is_none() {
            Self::with_event_sums(data, None, |_| 1.0, |_| 0.0)
        } else {
            let weight_at = |i: usize| sample_weight.as_ref().map_or(1.0, |weight| weight[i]);
            let offset_at = |i: usize| offset.as_ref().map_or(0.0, |offset| offset[i]);
            let eta_shift = (0..data.n_samples())
                .map(|i| offset_at(i) + weight_at(i).ln())
                .collect();
            Self::with_event_sums(data, Some(eta_shift), weight_at, offset_at)
        };
        inputs.sample_weight = sample_weight;
        inputs.offset = offset;
        if inputs.event_block_ends.is_empty() {
            return Err(Error::InvalidInput(
                "at least one positive-weight event is required".into(),
            ));
        }
        Ok(inputs)
    }

    /// Computes the weighted event sums of `CaseInputs` from the weight and offset of each sorted
    /// sample.
    fn with_event_sums(
        data: &CoxPrecomputed,
        eta_shift: Option<Vec<f64>>,
        weight: impl Fn(usize) -> f64,
        offset: impl Fn(usize) -> f64,
    ) -> Self {
        let mut event_block_ends = Vec::new();
        let mut event_block_weights = Vec::new();
        let mut event_feature_totals = vec![0.0; data.n_features];
        let mut event_offset_total = 0.0;
        let mut start = 0;
        for &end in &data.block_ends {
            let mut event_weight = 0.0;
            for i in start..end {
                if data.event[i] {
                    let weight = weight(i);
                    event_weight += weight;
                    event_offset_total += weight * offset(i);
                    for (total, &x) in event_feature_totals.iter_mut().zip(data.row(i)) {
                        *total += weight * x;
                    }
                }
            }
            if event_weight > 0.0 {
                event_block_ends.push(end);
                event_block_weights.push(event_weight);
            }
            start = end;
        }
        event_block_ends.shrink_to_fit();
        event_block_weights.shrink_to_fit();
        Self {
            sample_weight: None,
            offset: None,
            eta_shift,
            event_block_ends,
            event_block_weights,
            event_feature_totals,
            event_offset_total,
        }
    }

    fn n_event_blocks(&self) -> usize {
        self.event_block_ends.len()
    }

    /// Returns the end of the last event block. Later samples are not in the risk set of any
    /// positive-weight event.
    fn risk_set_rows(&self) -> usize {
        self.event_block_ends[self.event_block_ends.len() - 1]
    }
}

/// Computes the penalized log-likelihood, modified score, and Fisher information at `beta` for one
/// iteration of Newton-Raphson.
///
/// The Fisher information is `X.T @ diag(weights) @ X - x_bar.T @ diag(event_weights) @ x_bar`.
fn cox_quantities(
    data: &CoxPrecomputed,
    inputs: &CaseInputs,
    penalty_weight: f64,
    beta: &[f64],
    workspace: &mut CoxWorkspace,
) -> Result<IterationQuantities> {
    let k = data.n_features();
    let rows = inputs.risk_set_rows();
    let n_event_blocks = inputs.n_event_blocks();
    let design = MatRef::from_row_major_slice(&data.x[..rows * k], rows, k);

    let CoxWorkspace {
        matrix_scratch,
        pass,
        ..
    } = &mut *workspace;
    risk_set_pass(data, inputs, beta, pass);
    let x_bar = MatRef::from_row_major_slice(&pass.x_bar, n_event_blocks, k);

    // Backward over event blocks: normalize each sample's risk by `S0[e]` (the risk-set sum of the
    // first event block whose risk set contains sample `i`), replace `S0[e]` in `block_scratch[e]`
    // with the carry `S0[e] / S0[e + 1]`, and replace the running max of eta in `sample_scratch[i]`
    // with the Gram weight `normalized_risk[i] * cumulative_weight`. Here `cumulative_weight`
    // accumulates `sum_{f >= e} event_weight[f] * S0[e] / S0[f]`.
    let ends = inputs.event_block_ends.as_slice();
    let event_weight = inputs.event_block_weights.as_slice();
    let risk = pass.risk.as_mut_slice();
    let sample_scratch = pass.sample_scratch.as_mut_slice();
    let block_scratch = pass.block_scratch.as_mut_slice();
    let mut cumulative_weight = 0.0;
    let mut next_s0 = 0.0;
    let mut next_max = 0.0;
    let mut end = rows;
    for e in (0..n_event_blocks).rev() {
        let start = if e == 0 { 0 } else { ends[e - 1] };
        let block_max = sample_scratch[end - 1];
        let block_s0 = block_scratch[e];
        let carry = if e + 1 < n_event_blocks {
            let ratio = block_s0 / next_s0;
            if block_max < next_max {
                ratio * (block_max - next_max).exp()
            } else {
                ratio
            }
        } else {
            0.0
        };
        cumulative_weight = event_weight[e] + carry * cumulative_weight;
        block_scratch[e] = carry;
        let inverse_s0 = 1.0 / block_s0;
        // Convert a risk from the scale of `max` to the scale of `block_max`.
        let factor_at = |max: f64| {
            if max < block_max {
                (max - block_max).exp() * inverse_s0
            } else {
                inverse_s0
            }
        };
        let mut factor_max = block_max;
        let mut factor = inverse_s0;
        for i in (start..end).rev() {
            let max = sample_scratch[i];
            if max < factor_max {
                factor_max = max;
                factor = factor_at(max);
            }
            let normalized = risk[i] * factor;
            risk[i] = normalized;
            sample_scratch[i] = normalized * cumulative_weight;
        }
        next_s0 = block_s0;
        next_max = block_max;
        end = start;
    }
    let weights = pass.sample_scratch.as_slice();

    let mut information = weighted_gram(design, weights, matrix_scratch);
    let gram_diagonal: Vec<f64> = (0..k).map(|j| information[(j, j)]).collect();
    let mean_gram = weighted_gram(x_bar, &inputs.event_block_weights, matrix_scratch);
    for r in 0..k {
        for s in 0..k {
            information[(r, s)] -= mean_gram[(r, s)];
        }
    }

    let mut quantities = IterationQuantities {
        log_likelihood: pass.log_likelihood,
        log_likelihood_scale: pass.log_likelihood_scale,
        modified_score: pass.score.clone(),
        step_matrix: information,
        information: None,
        gram_diagonal: Some(gram_diagonal),
    };

    // A rank-deficient design makes the information singular at every beta. Because a full-rank
    // design can also make the information numerically singular at extreme beta, only the first
    // evaluation of a workspace checks the rank.
    if !workspace.rank_checked {
        check_design_rank(data, inputs, &quantities.step_matrix)?;
        workspace.rank_checked = true;
    }
    if penalty_weight == 0.0 {
        return Ok(quantities);
    }

    let cholesky = factor_information(&quantities.step_matrix)?;
    firth_correction(
        data,
        inputs,
        &cholesky.inverse,
        penalty_weight,
        &mut quantities.modified_score,
        workspace,
    );
    quantities.log_likelihood += penalty_weight * cholesky.log_determinant;
    quantities.log_likelihood_scale += penalty_weight * cholesky.log_determinant_scale;

    Ok(quantities)
}

/// Returns `RankDeficient` when some combination of the columns, such as the sum of a full set of
/// indicator columns, is constant over the positive-weight samples among the first
/// `inputs.risk_set_rows()` samples. Those samples form the largest risk set of a positive-weight
/// event. The information is then singular. `cox_quantities` forms the information as a difference
/// of two Gram matrices. Rounding in that difference can put the smallest pivot above the cutoff of
/// `factor_information`. The QR factorization of the design with a column of ones runs only when
/// the Cholesky factorization of the information fails or when its `minimum_relative_pivot` is at
/// most `sqrt(max(n, k + 1)·eps)`.
fn check_design_rank(
    data: &CoxPrecomputed,
    inputs: &CaseInputs,
    information: &Mat<f64>,
) -> Result<()> {
    let k = data.n_features();
    let tolerance = (data.n_samples().max(k + 1) as f64 * f64::EPSILON).sqrt();
    match cholesky_factor_logdet(information) {
        Ok(cholesky) if cholesky.minimum_relative_pivot > tolerance => return Ok(()),
        Ok(_) | Err(Error::NotPositiveDefinite) => {},
        Err(error) => return Err(error),
    }
    // Zero-weight samples have an `eta_shift` of negative infinity.
    let rows: Vec<usize> = (0..inputs.risk_set_rows())
        .filter(|&i| {
            inputs
                .eta_shift
                .as_ref()
                .is_none_or(|shift| shift[i] > f64::NEG_INFINITY)
        })
        .collect();
    let pivots = normalized_qr_pivots(rows.len(), k + 1, |i, j| {
        if j == k { 1.0 } else { data.row(rows[i])[j] }
    });
    let cutoff = rows.len().max(k + 1) as f64 * f64::EPSILON * pivots[0];
    let rank = pivots.iter().filter(|&&pivot| pivot > cutoff).count();
    if rank < k + 1 {
        return Err(Error::RankDeficient {
            rank: rank.saturating_sub(1),
            required: k,
        });
    }
    Ok(())
}

/// Returns the inverse and log-determinant of the information, or `RankDeficient` when it is
/// numerically singular.
///
/// Plain Cholesky factors the information first. If the plain factor's smallest pivot is at or
/// below the rank cutoff of `pivoted_cholesky_inverse_logdet`, this function calls
/// `pivoted_cholesky_inverse_logdet` instead.
fn factor_information(information: &Mat<f64>) -> Result<CholeskySummary> {
    let k = information.nrows();
    let diagonal_scale = (0..k)
        .map(|i| information[(i, i)].abs())
        .fold(0.0_f64, f64::max);
    let pivot_cutoff = k as f64 * f64::EPSILON * diagonal_scale;
    match cholesky_inverse_logdet(information) {
        Ok(cholesky) if cholesky.minimum_pivot * cholesky.minimum_pivot > pivot_cutoff => {
            Ok(cholesky)
        },
        Ok(_) | Err(Error::NotPositiveDefinite) => pivoted_cholesky_inverse_logdet(information),
        Err(error) => Err(error),
    }
}

/// Adds the Firth correction to `modified_score`.
///
/// For coefficient `t`, the correction is
/// `penalty_weight * trace(fisher_inverse @ d_fisher/d_beta[t])`.
// `#[inline(never)]` limits the code size of `cox_quantities`. Benchmark fits before removing it.
#[inline(never)]
fn firth_correction(
    data: &CoxPrecomputed,
    inputs: &CaseInputs,
    fisher_inverse: &Mat<f64>,
    penalty_weight: f64,
    modified_score: &mut [f64],
    workspace: &mut CoxWorkspace,
) {
    let k = data.n_features();
    let rows = inputs.risk_set_rows();
    let n_event_blocks = inputs.n_event_blocks();
    let design = MatRef::from_row_major_slice(&data.x[..rows * k], rows, k);
    let CoxWorkspace {
        matrix_scratch,
        pass,
        firth,
        ..
    } = workspace;
    let FirthWorkspace { h_bar, transformed } = firth;

    // `hat[i] = dot(x[i] @ fisher_inverse, x[i])`.
    quadratic_form_rows(
        design,
        fisher_inverse,
        &mut pass.sample_scratch,
        matrix_scratch,
    );
    let ends = inputs.event_block_ends.as_slice();
    let event_weight = inputs.event_block_weights.as_slice();
    let normalized_risk = pass.risk.as_slice();
    let hat = pass.sample_scratch.as_slice();
    let carry = pass.block_scratch.as_slice();

    // `h_bar[e]` is the risk-weighted mean of `hat` over block `e`'s risk set; multiplying
    // `h_bar[e - 1]` by `carry[e - 1]` rescales the previous mean to `S0[e]`.
    h_bar.resize(n_event_blocks, 0.0);
    let mut start = 0;
    for (e, &end) in ends.iter().enumerate() {
        let sum: f64 = normalized_risk[start..end]
            .iter()
            .zip(&hat[start..end])
            .map(|(risk, h)| risk * h)
            .sum();
        h_bar[e] = if e == 0 {
            sum
        } else {
            carry[e - 1] * h_bar[e - 1] + sum
        };
        start = end;
    }

    // Accumulate design' residual - x_bar' block_residual over the blocks in reverse.
    let mut correction = vec![0.0; k];
    let x_bar = MatRef::from_row_major_slice(&pass.x_bar, n_event_blocks, k);
    let chunk_rows = (FIRTH_CHUNK_BYTES / (size_of::<f64>() * k)).max(1);
    with_const_k!(
        k,
        reverse_rows(
            data,
            inputs,
            &pass.x_bar,
            carry,
            fisher_inverse,
            chunk_rows,
            hat,
            h_bar,
            normalized_risk,
            transformed,
            &mut correction,
        ),
        dispatch!(Level::new(), simd => {
            let mut cumulative = vec![0.0; k];
            let mut cumulative_weight = 0.0;
            for_each_transformed_mean(x_bar, fisher_inverse, chunk_rows, transformed, |e, transformed_e| {
                for (value, &mean) in cumulative.iter_mut().zip(transformed_e) {
                    *value = event_weight[e] * mean + carry[e] * *value;
                }
                cumulative_weight = event_weight[e] + carry[e] * cumulative_weight;
                let start = if e == 0 { 0 } else { ends[e - 1] };
                for i in (start..ends[e]).rev() {
                    let row = data.row(i);
                    let form = dot(simd, row, &cumulative);
                    let weight = normalized_risk[i] * cumulative_weight;
                    let residual = weight * hat[i] - 2.0 * normalized_risk[i] * form;
                    axpy(simd, &mut correction, residual, row);
                }
                let x_bar_row = &pass.x_bar[e * k..(e + 1) * k];
                let mean_form = dot(simd, x_bar_row, transformed_e);
                let block_residual = event_weight[e] * (h_bar[e] - 2.0 * mean_form);
                axpy(simd, &mut correction, -block_residual, x_bar_row);
            });
        })
    );
    for (score, correction) in modified_score.iter_mut().zip(&correction) {
        *score += penalty_weight * correction;
    }
}

/// Results of one streaming pass over the samples in descending time order.
///
/// The per-sample buffers cover the first `CaseInputs::risk_set_rows` samples, and the per-block
/// buffers cover the event blocks.
struct RiskSetPass {
    /// Coefficients that `risk_set_pass` used to compute the other fields.
    beta: Vec<f64>,
    /// Per-sample risk buffer: `weight_i * exp(eta_i - m_i)` after `risk_set_pass` (where `m_i`
    /// is the running maximum in `sample_scratch`), then normalized in `cox_quantities` by the
    /// risk-set sum of the first event block whose risk set contains sample `i`.
    risk: Vec<f64>,
    /// Reused per-sample buffer: running max of `eta + ln(weight)` over `0..=i` after
    /// `risk_set_pass`, Gram weights after normalization in `cox_quantities`, and hat values
    /// (`x_i @ I^-1 @ x_i'`) in `firth_correction`.
    sample_scratch: Vec<f64>,
    /// Reused per-event-block buffer: scaled risk-set sum `S0[e]` after `risk_set_pass`, then
    /// overwritten in `cox_quantities` with the carry ratio `S0[e] / S0[e + 1]` (`0.0` for the
    /// last block).
    block_scratch: Vec<f64>,
    /// Unscaled log risk-set sum `running_max + ln(S0)` for each event block.
    log_s0: Vec<f64>,
    /// Risk-weighted covariate means at each event block, row-major `(n_event_blocks, k)`.
    x_bar: Vec<f64>,
    log_likelihood: f64,
    log_likelihood_scale: f64,
    score: Vec<f64>,
}

/// Reusable scratch buffers for Cox likelihood evaluations.
struct CoxWorkspace {
    matrix_scratch: MatrixScratch,
    pass: RiskSetPass,
    firth: FirthWorkspace,
    rank_checked: bool,
}

/// The penalized partial log-likelihood of one Cox data set.
struct CoxObjective<'a> {
    data: &'a CoxPrecomputed,
    inputs: &'a CaseInputs,
    penalty_weight: f64,
    workspace: CoxWorkspace,
}

impl<'a> CoxObjective<'a> {
    fn new(data: &'a CoxPrecomputed, inputs: &'a CaseInputs, penalty_weight: f64) -> Self {
        Self {
            data,
            inputs,
            penalty_weight,
            workspace: CoxWorkspace::new(data.n_features()),
        }
    }

    fn evaluate(&mut self, beta: &[f64]) -> Result<IterationQuantities> {
        cox_quantities(
            self.data,
            self.inputs,
            self.penalty_weight,
            beta,
            &mut self.workspace,
        )
    }
}

impl Objective for CoxObjective<'_> {
    fn evaluate(&mut self, beta: &[f64]) -> Result<IterationQuantities> {
        CoxObjective::evaluate(self, beta)
    }

    fn linear_predictor_step_exceeds(&self, delta: &[f64], limit: f64) -> bool {
        // Penalized fits have a strictly finite maximizer, so only unpenalized fits can diverge
        // under monotone likelihood while rescaling keeps `max_delta` small.
        if self.penalty_weight > 0.0 {
            return false;
        }
        let mut min_step = f64::INFINITY;
        let mut max_step = f64::NEG_INFINITY;
        for i in 0..self.inputs.risk_set_rows() {
            if self
                .inputs
                .eta_shift
                .as_ref()
                .is_some_and(|shift| shift[i] == f64::NEG_INFINITY)
            {
                continue;
            }
            let step: f64 = self
                .data
                .row(i)
                .iter()
                .zip(delta)
                .map(|(&x, &d)| x * d)
                .sum();
            if !step.is_finite() {
                return true;
            }
            min_step = min_step.min(step);
            max_step = max_step.max(step);
            if max_step - min_step >= limit {
                return true;
            }
        }
        false
    }
}

struct FirthWorkspace {
    h_bar: Vec<f64>,
    /// `x_bar @ fisher_inverse` for one chunk of event blocks.
    transformed: Vec<f64>,
}

impl CoxWorkspace {
    fn new(k: usize) -> Self {
        Self {
            matrix_scratch: MatrixScratch::default(),
            pass: RiskSetPass {
                beta: Vec::new(),
                risk: Vec::new(),
                sample_scratch: Vec::new(),
                block_scratch: Vec::new(),
                log_s0: Vec::new(),
                x_bar: Vec::new(),
                log_likelihood: 0.0,
                log_likelihood_scale: 0.0,
                score: vec![0.0; k],
            },
            firth: FirthWorkspace {
                h_bar: Vec::new(),
                transformed: Vec::new(),
            },
            rank_checked: false,
        }
    }
}

/// Computes the partial log-likelihood, score, and risk-set summaries.
#[expect(clippy::too_many_lines)]
fn risk_set_pass(data: &CoxPrecomputed, inputs: &CaseInputs, beta: &[f64], pass: &mut RiskSetPass) {
    let k = data.n_features();
    let rows = inputs.risk_set_rows();
    let n_event_blocks = inputs.n_event_blocks();
    let RiskSetPass {
        beta: pass_beta,
        risk,
        sample_scratch,
        block_scratch,
        log_s0,
        x_bar,
        log_likelihood,
        log_likelihood_scale,
        score,
    } = pass;
    pass_beta.clear();
    pass_beta.extend_from_slice(beta);
    risk.resize(rows, 0.0);
    sample_scratch.resize(rows, 0.0);
    block_scratch.resize(n_event_blocks, 0.0);
    log_s0.resize(n_event_blocks, 0.0);
    x_bar.resize(n_event_blocks * k, 0.0);
    let scaled_risk = risk.as_mut_slice();
    let running_max_eta = sample_scratch.as_mut_slice();
    let block_s0 = block_scratch.as_mut_slice();
    let log_s0 = log_s0.as_mut_slice();
    let x_bar = x_bar.as_mut_slice();
    // With fewer than 16 features, a scalar dot product per row is faster than the matrix-vector
    // product `X @ beta`.
    let use_matvec = k >= 16;
    if use_matvec {
        matmul(
            ColMut::from_slice_mut(scaled_risk),
            Accum::Replace,
            MatRef::from_row_major_slice(&data.x[..rows * k], rows, k),
            ColRef::from_slice(beta),
            1.0,
            Par::Seq,
        );
    }
    // `scaled_risk` holds the linear predictors until `exp_shifted` overwrites them. Adding
    // `eta_shift` applies the offsets and makes each risk `weight * exp(eta)`.
    let eta_shift = inputs.eta_shift.as_deref();
    let mut max_eta = f64::NEG_INFINITY;
    for i in 0..rows {
        if !use_matvec {
            scaled_risk[i] = data.row(i).iter().zip(beta).map(|(x, b)| x * b).sum();
        }
        if let Some(eta_shift) = eta_shift {
            scaled_risk[i] += eta_shift[i];
        }
        max_eta = max_eta.max(scaled_risk[i]);
        running_max_eta[i] = max_eta;
    }
    // The running maximum is negative infinity at the samples before the first positive weight.
    // Setting their risks to zero avoids the NaN result of `exp(-inf - (-inf))`.
    let first = running_max_eta.partition_point(|&max| max == f64::NEG_INFINITY);
    scaled_risk[..first].fill(0.0);
    exp_shifted(&mut scaled_risk[first..], &running_max_eta[first..]);

    // `CaseInputs` contains the event totals of the score and the log-likelihood. The scan computes
    // only the risk-set terms.
    let mut log_likelihood_sum = CompensatedSum::default();
    let mut log_likelihood_abs = 0.0;
    let score = score.as_mut_slice();
    score.copy_from_slice(&inputs.event_feature_totals);
    with_const_k!(
        k,
        scan_rows(
            data,
            inputs,
            scaled_risk,
            running_max_eta,
            block_s0,
            log_s0,
            x_bar,
            score,
            &mut log_likelihood_sum,
            &mut log_likelihood_abs,
        ),
        {
            let event_block_ends = inputs.event_block_ends.as_slice();
            let mut s0 = CompensatedSum::default();
            let mut s1 = vec![0.0; k];

            let mut e = 0;
            for i in 0..rows {
                let row = data.row(i);
                let risk = scaled_risk[i];
                // Rescale the earlier sums when the running maximum changes.
                if i > 0 && running_max_eta[i] > running_max_eta[i - 1] {
                    let rescale = (running_max_eta[i - 1] - running_max_eta[i]).exp();
                    s0.scale(rescale);
                    for s1 in &mut s1 {
                        *s1 *= rescale;
                    }
                }
                s0.add(risk);
                for (s1, &x) in s1.iter_mut().zip(row) {
                    *s1 += x * risk;
                }

                if i + 1 != event_block_ends[e] {
                    continue;
                }
                let event_weight = inputs.event_block_weights[e];
                let s0 = s0.total();
                let s0_inv = 1.0 / s0;
                // `x_bar` is the risk-weighted mean of the covariates over the risk set.
                let means = &mut x_bar[e * k..(e + 1) * k];
                for ((mean, &s1), score) in means.iter_mut().zip(&s1).zip(score.iter_mut()) {
                    *mean = s1 * s0_inv;
                    *score -= event_weight * *mean;
                }
                // Add the running maximum back to undo the risk-set scaling.
                let s0_ln = s0.ln();
                log_s0[e] = running_max_eta[i] + s0_ln;
                log_likelihood_sum.add(-event_weight * log_s0[e]);
                log_likelihood_abs += event_weight * (1.0 + running_max_eta[i].abs() + s0_ln.abs());
                block_s0[e] = s0;
                e += 1;
            }
        },
    );
    let mut event_eta = 0.0;
    let mut event_eta_abs = 0.0;
    for (&total, &beta) in inputs.event_feature_totals.iter().zip(beta) {
        let term = total * beta;
        event_eta += term;
        event_eta_abs += term.abs();
    }
    *log_likelihood = event_eta + inputs.event_offset_total + log_likelihood_sum.total();
    *log_likelihood_scale = event_eta_abs + inputs.event_offset_total.abs() + log_likelihood_abs;
}

/// Runs the loop of `risk_set_pass` over the samples for `K` features.
#[inline(always)]
#[expect(clippy::too_many_arguments)]
fn scan_rows<S: Simd, const K: usize>(
    _simd: S,
    data: &CoxPrecomputed,
    inputs: &CaseInputs,
    scaled_risk: &[f64],
    running_max_eta: &[f64],
    block_s0: &mut [f64],
    log_s0: &mut [f64],
    x_bar: &mut [f64],
    score: &mut [f64],
    log_likelihood_sum: &mut CompensatedSum,
    log_likelihood_abs: &mut f64,
) {
    let event_block_ends = inputs.event_block_ends.as_slice();
    let (rows, _) = data.x[..inputs.risk_set_rows() * K].as_chunks::<K>();
    let (means, _) = x_bar.as_chunks_mut::<K>();
    let mut score_sums = [0.0; K];
    score_sums.copy_from_slice(score);
    let mut s0 = CompensatedSum::default();
    let mut s1 = [0.0; K];
    let mut e = 0;
    for (i, row) in rows.iter().enumerate() {
        let risk = scaled_risk[i];
        // Rescale the earlier sums when the running maximum changes.
        if i > 0 && running_max_eta[i] > running_max_eta[i - 1] {
            let rescale = (running_max_eta[i - 1] - running_max_eta[i]).exp();
            s0.scale(rescale);
            for s1 in &mut s1 {
                *s1 *= rescale;
            }
        }
        s0.add(risk);
        for j in 0..K {
            s1[j] += row[j] * risk;
        }
        if i + 1 != event_block_ends[e] {
            continue;
        }
        let event_weight = inputs.event_block_weights[e];
        let s0 = s0.total();
        let s0_inv = 1.0 / s0;
        // `x_bar` is the risk-weighted mean of the covariates over the risk set.
        let mean = &mut means[e];
        for j in 0..K {
            mean[j] = s1[j] * s0_inv;
            score_sums[j] -= event_weight * mean[j];
        }
        // Add the running maximum back to undo the risk-set scaling.
        let s0_ln = s0.ln();
        log_s0[e] = running_max_eta[i] + s0_ln;
        log_likelihood_sum.add(-event_weight * log_s0[e]);
        *log_likelihood_abs += event_weight * (1.0 + running_max_eta[i].abs() + s0_ln.abs());
        block_s0[e] = s0;
        e += 1;
    }
    score.copy_from_slice(&score_sums);
}

/// Bytes per chunk of `x_bar @ fisher_inverse` in `firth_correction`. A chunk this size stays in
/// the L2 cache while the reverse pass reads it.
const FIRTH_CHUNK_BYTES: usize = 256 * 1024;

/// Calls `visit(e, x_bar[e] @ fisher_inverse)` for the rows `e` of `x_bar` in reverse order.
/// `rows_mul` computes the products into `transformed` for `chunk_rows` rows at a time.
#[inline(always)]
fn for_each_transformed_mean(
    x_bar: MatRef<f64>,
    fisher_inverse: &Mat<f64>,
    chunk_rows: usize,
    transformed: &mut Vec<f64>,
    mut visit: impl FnMut(usize, &[f64]),
) {
    let (n_blocks, k) = x_bar.shape();
    transformed.resize(chunk_rows.min(n_blocks) * k, 0.0);
    let mut chunk_end = n_blocks;
    while chunk_end > 0 {
        let chunk_start = chunk_end.saturating_sub(chunk_rows);
        let rows = chunk_end - chunk_start;
        let chunk = &mut transformed[..rows * k];
        rows_mul(
            x_bar.subrows(chunk_start, rows),
            fisher_inverse,
            MatMut::from_row_major_slice_mut(chunk, rows, k),
        );
        for e in (chunk_start..chunk_end).rev() {
            let offset = (e - chunk_start) * k;
            visit(e, &chunk[offset..offset + k]);
        }
        chunk_end = chunk_start;
    }
}

/// Runs the reverse pass of `firth_correction` for `K` features, with row-major
/// `(n_event_blocks, K)` risk-set means in `x_bar`.
#[inline(always)]
#[expect(clippy::too_many_arguments)]
fn reverse_rows<S: Simd, const K: usize>(
    simd: S,
    data: &CoxPrecomputed,
    inputs: &CaseInputs,
    x_bar: &[f64],
    carry: &[f64],
    fisher_inverse: &Mat<f64>,
    chunk_rows: usize,
    hat: &[f64],
    h_bar: &[f64],
    normalized_risk: &[f64],
    transformed: &mut Vec<f64>,
    correction: &mut [f64],
) {
    let (rows, _) = data.x.as_chunks::<K>();
    let (means, _) = x_bar.as_chunks::<K>();
    let ends = inputs.event_block_ends.as_slice();
    let event_weight = inputs.event_block_weights.as_slice();
    // `cumulative` is the sum of `event_weight[f] * S0[e] / S0[f] * x_bar[f] @ fisher_inverse` over
    // the blocks `f >= e`, and `cumulative_weight` is the sum of `event_weight[f] * S0[e] / S0[f]`.
    // `S0[e]` is the risk-set sum of block `e`.
    let mut cumulative = [0.0; K];
    let mut cumulative_weight = 0.0;
    let mut sums = [0.0; K];
    for_each_transformed_mean(
        MatRef::from_row_major_slice(x_bar, inputs.n_event_blocks(), K),
        fisher_inverse,
        chunk_rows,
        transformed,
        |e, transformed_e| {
            for j in 0..K {
                cumulative[j] = event_weight[e] * transformed_e[j] + carry[e] * cumulative[j];
            }
            cumulative_weight = event_weight[e] + carry[e] * cumulative_weight;
            let start = if e == 0 { 0 } else { ends[e - 1] };
            for i in (start..ends[e]).rev() {
                let row = &rows[i];
                let form = dot(simd, row, &cumulative);
                let weight = normalized_risk[i] * cumulative_weight;
                let residual = weight * hat[i] - 2.0 * normalized_risk[i] * form;
                for j in 0..K {
                    sums[j] += residual * row[j];
                }
            }
            let mean_form = dot(simd, &means[e], transformed_e);
            let block_residual = event_weight[e] * (h_bar[e] - 2.0 * mean_form);
            for j in 0..K {
                sums[j] -= block_residual * means[e][j];
            }
        },
    );
    correction.copy_from_slice(&sums);
}

fn validate_survival_data(n_samples: usize, event: &[bool], time: &[f64]) -> Result<()> {
    if n_samples < 2 {
        return Err(Error::InvalidDimensions(format!(
            "Cox regression requires at least 2 samples, got {n_samples}"
        )));
    }
    if event.len() != n_samples || time.len() != n_samples {
        return Err(Error::InvalidDimensions(format!(
            "expected {n_samples} samples, got {} in event and {} in time",
            event.len(),
            time.len()
        )));
    }
    validate_times(time)?;
    if !event.iter().any(|&value| value) {
        return Err(Error::InvalidInput(
            "at least one event is required to fit a Cox model".to_string(),
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn transformed_means_match_for_every_chunk_size() {
        let (n_blocks, k) = (10, 9);
        let values: Vec<f64> = (0..n_blocks * k)
            .map(|i| ((i * 7) % 11) as f64 - 5.0)
            .collect();
        let x_bar = MatRef::from_row_major_slice(&values, n_blocks, k);
        let matrix = Mat::from_fn(k, k, |i, j| 1.0 / (1.0 + i as f64 + j as f64));
        for chunk_rows in [1, 3, n_blocks, 64] {
            let mut visited = Vec::new();
            for_each_transformed_mean(x_bar, &matrix, chunk_rows, &mut Vec::new(), |e, row| {
                visited.push((e, row.to_vec()));
            });
            let order: Vec<usize> = visited.iter().map(|(e, _)| *e).collect();
            assert_eq!(order, (0..n_blocks).rev().collect::<Vec<_>>());
            for (e, row) in &visited {
                for (j, &value) in row.iter().enumerate() {
                    let direct: f64 = (0..k).map(|m| x_bar[(*e, m)] * matrix[(m, j)]).sum();
                    assert!(
                        (value - direct).abs() < 1e-12,
                        "chunk_rows {chunk_rows}, block {e}: {value} vs {direct}"
                    );
                }
            }
        }
    }

    fn block_fixture() -> CoxPrecomputed {
        let x_data = [
            10.0, 1.0, // time 2, event 1
            20.0, 0.0, // time 5, event 1
            30.0, 3.0, // time 2, event 0
            40.0, 2.0, // time 5, event 1
            50.0, 5.0, // time 3, event 1
            60.0, 4.0, // time 4, event 0
        ];
        let x = MatrixView::from_row_major(&x_data, 6, 2).unwrap();
        let time = [2.0, 5.0, 2.0, 5.0, 3.0, 4.0];
        let event = [true, true, false, true, true, false];
        CoxPrecomputed::from_data(x, &time, &event)
    }

    /// The data come from the example of two individuals and one covariate in Section 2 of Heinze
    /// and Schemper (2001).
    #[test]
    fn two_individual_example_matches_log3() {
        let x_data = [1.0, 0.0];
        let x = MatrixView::from_row_major(&x_data, 2, 1).unwrap();
        let time = [1.0, 2.0];
        let event = [true, false];
        let expected = 3.0_f64.ln();

        let data = CoxPrecomputed::from_data(x, &time, &event);
        let inputs = CaseInputs::new(&data, None, None).unwrap();
        let quantities =
            cox_quantities(&data, &inputs, 0.5, &[expected], &mut CoxWorkspace::new(1)).unwrap();
        assert!(
            quantities.modified_score[0].abs() < 1e-12,
            "got {}",
            quantities.modified_score[0]
        );

        let fit = CoxData::new(x, &time, &event)
            .unwrap()
            .model()
            .fit()
            .unwrap();
        assert!(fit.status().is_converged());
        assert!(
            (fit.coefficients()[0] - expected).abs() < 1e-6,
            "got {}, expected {expected}",
            fit.coefficients()[0]
        );
    }

    /// With one coefficient, the constrained fit has no free coefficients. The LRT then evaluates
    /// the penalized log-likelihood at beta = 0 without running the solver.
    #[test]
    fn lrt_single_parameter() {
        let x_data = [1.0, 0.0];
        let x = MatrixView::from_row_major(&x_data, 2, 1).unwrap();
        let time = [1.0, 2.0];
        let event = [true, false];

        let fit = CoxData::new(x, &time, &event)
            .unwrap()
            .model()
            .fit()
            .unwrap();
        let lrt = fit.likelihood_ratio_test(&[0], true).unwrap();
        assert!(lrt.is_valid(), "status {:?}", lrt.status());

        let data = CoxPrecomputed::from_data(x, &time, &event);
        let inputs = CaseInputs::new(&data, None, None).unwrap();
        let null = cox_quantities(&data, &inputs, 0.5, &[0.0], &mut CoxWorkspace::new(1)).unwrap();
        let chi_squared = 2.0 * (fit.log_likelihood() - null.log_likelihood);

        assert!(
            (lrt.chi_squared() - chi_squared).abs() < 1e-12,
            "got {}, expected {chi_squared}",
            lrt.chi_squared()
        );
    }

    #[test]
    fn baseline_hazard_matches_direct_log_sum_exp() {
        let n = 1_500;
        let k = 3;
        let data = generated_fixture(n, k);
        let beta = [0.7, -0.4, 0.25];
        let center_linear_predictor: f64 = data
            .feature_centers
            .iter()
            .zip(&beta)
            .map(|(center, coefficient)| center * coefficient)
            .sum();

        for weighted in [false, true] {
            let (inputs, weight, offset) = fixture_inputs(&data, weighted);
            let mut workspace = CoxWorkspace::new(k);
            cox_quantities(&data, &inputs, 0.5, &beta, &mut workspace).unwrap();
            let (unique_times, log_cumulative_hazard) =
                baseline_hazard(&data, &inputs, &workspace.pass);

            let eta: Vec<f64> = (0..data.n_samples())
                .map(|i| {
                    data.row(i)
                        .iter()
                        .zip(&beta)
                        .map(|(x, b)| x * b)
                        .sum::<f64>()
                        + center_linear_predictor
                        + offset[i]
                })
                .collect();
            let mut expected_times = Vec::new();
            let mut increments = Vec::new();
            let mut start = 0;
            for &end in &data.block_ends {
                let d: f64 = (start..end)
                    .filter(|&i| data.event[i])
                    .map(|i| weight[i])
                    .sum();
                start = end;
                if d == 0.0 {
                    continue;
                }
                let shift = eta[..end].iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let log_s0 = shift
                    + (0..end)
                        .map(|i| weight[i] * (eta[i] - shift).exp())
                        .sum::<f64>()
                        .ln();
                expected_times.push(data.time[end - 1]);
                increments.push(d.ln() - log_s0);
            }
            expected_times.reverse();
            increments.reverse();
            let mut expected = increments;
            for i in 1..expected.len() {
                expected[i] = log_add_exp(expected[i - 1], expected[i]);
            }

            assert_eq!(unique_times, expected_times);
            assert!(unique_times.len() > 100);
            for (observed, expected) in log_cumulative_hazard.iter().zip(&expected) {
                assert!(
                    (observed - expected).abs() <= 1e-12 * expected.abs().max(1.0),
                    "weighted={weighted}: {observed} vs {expected}"
                );
            }
        }
    }

    fn log_add_exp(a: f64, b: f64) -> f64 {
        a.max(b) + (-(a - b).abs()).exp().ln_1p()
    }

    /// Data with tied times, eventless blocks, and one extreme linear predictor that raises the
    /// running maximum partway through the descending-time order.
    fn generated_fixture(n: usize, k: usize) -> CoxPrecomputed {
        let mut state = 0x9e37_79b9_7f4a_7c15_u64;
        let mut next = || {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            (state >> 11) as f64 / 9_007_199_254_740_992.0
        };
        let mut x_data: Vec<f64> = (0..n * k).map(|_| 2.0 * next() - 1.0).collect();
        let time: Vec<f64> = (0..n)
            .map(|_| (1.0 + (next() * 300.0).floor()) / 10.0)
            .collect();
        let event: Vec<bool> = (0..n).map(|_| next() < 0.6).collect();
        x_data[7 * k] = 60.0;
        let x = MatrixView::from_row_major(&x_data, n, k).unwrap();
        CoxPrecomputed::from_data(x, &time, &event)
    }

    /// Returns case inputs for `data`, and their weights and offsets in sorted order. When
    /// `weighted` is false, the inputs come from `CaseInputs::new(data, None, None)`. When
    /// `weighted` is true, the weights include zero and non-integer values. The five samples with
    /// the latest times also have zero weight.
    fn fixture_inputs(data: &CoxPrecomputed, weighted: bool) -> (CaseInputs, Vec<f64>, Vec<f64>) {
        let n = data.n_input_rows;
        let (mut weight, mut offset) = (vec![1.0; n], vec![0.0; n]);
        let inputs = if weighted {
            for row in 0..n {
                weight[row] = [0.0, 0.5, 1.0, 2.5][row % 4];
                offset[row] = 0.3 * ((row % 5) as f64 - 2.0);
            }
            for &row in &data.order[..5] {
                weight[row] = 0.0;
            }
            CaseInputs::new(data, Some(&weight), Some(&offset))
        } else {
            CaseInputs::new(data, None, None)
        };
        let sorted = |values: &[f64]| data.order.iter().map(|&row| values[row]).collect();
        (inputs.unwrap(), sorted(&weight), sorted(&offset))
    }

    /// Computes the penalized partial log-likelihood, the Fisher information, and the
    /// Firth-modified score directly from the moments `S0 = sum w exp(eta)`,
    /// `S1 = sum w exp(eta) x`, `S2 = sum w exp(eta) x x'`, and `S3_t = sum w exp(eta) x_t x x'` of
    /// each risk set. The risk set of a block contains every row of the sorted data up to the end
    /// of that block. The weights `w` and the offsets in `eta` are in sorted order.
    #[expect(clippy::needless_range_loop)]
    fn direct_cox_quantities(
        data: &CoxPrecomputed,
        weight: &[f64],
        offset: &[f64],
        penalty_weight: f64,
        beta: &[f64],
    ) -> (f64, Vec<f64>, Mat<f64>, Vec<Mat<f64>>, f64) {
        let n = data.n_samples();
        let k = data.n_features();
        let eta: Vec<f64> = (0..n)
            .map(|i| {
                data.row(i)
                    .iter()
                    .zip(beta)
                    .map(|(x, b)| x * b)
                    .sum::<f64>()
                    + offset[i]
            })
            .collect();
        let shift = eta.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let risk: Vec<f64> = (0..n).map(|i| weight[i] * (eta[i] - shift).exp()).collect();

        let mut log_likelihood = 0.0;
        let mut score = vec![0.0; k];
        let mut fisher = Mat::<f64>::zeros(k, k);
        let mut fisher_derivatives = vec![Mat::<f64>::zeros(k, k); k];
        let mut mean_gram_scale = 0.0_f64;
        let mut start = 0;
        for &end in &data.block_ends {
            let d: f64 = (start..end)
                .filter(|&i| data.event[i])
                .map(|i| weight[i])
                .sum();
            start = end;
            if d == 0.0 {
                continue;
            }
            let s0: f64 = risk[..end].iter().sum();
            let mut s1 = vec![0.0; k];
            let mut s2 = Mat::<f64>::zeros(k, k);
            let mut s3 = vec![Mat::<f64>::zeros(k, k); k];
            for i in 0..end {
                let row = data.row(i);
                for r in 0..k {
                    s1[r] += risk[i] * row[r];
                    for s in 0..k {
                        s2[(r, s)] += risk[i] * row[r] * row[s];
                        for t in 0..k {
                            s3[t][(r, s)] += risk[i] * row[t] * row[r] * row[s];
                        }
                    }
                }
            }
            let x_bar: Vec<f64> = s1.iter().map(|v| v / s0).collect();
            let max_mean = x_bar
                .iter()
                .fold(0.0_f64, |scale, value| scale.max(value.abs()));
            mean_gram_scale += d * max_mean * max_mean;
            for r in 0..k {
                score[r] -= d * x_bar[r];
                for s in 0..k {
                    let information = s2[(r, s)] / s0 - x_bar[r] * x_bar[s];
                    fisher[(r, s)] += d * information;
                    // d/d beta_t of `S2/S0 - x_bar x_bar'`.
                    for t in 0..k {
                        fisher_derivatives[t][(r, s)] += d
                            * (s3[t][(r, s)] / s0
                                - x_bar[t] * s2[(r, s)] / s0
                                - s2[(r, t)] / s0 * x_bar[s]
                                - x_bar[r] * s2[(t, s)] / s0
                                + 2.0 * x_bar[t] * x_bar[r] * x_bar[s]);
                    }
                }
            }
            log_likelihood -= d * (shift + s0.ln());
        }
        for i in (0..n).filter(|&i| data.event[i]) {
            log_likelihood += weight[i] * eta[i];
            for (score, &x) in score.iter_mut().zip(data.row(i)) {
                *score += weight[i] * x;
            }
        }
        let summary = cholesky_inverse_logdet(&fisher).unwrap();
        log_likelihood += penalty_weight * summary.log_determinant;
        let mut modified_score = score;
        for (t, entry) in modified_score.iter_mut().enumerate() {
            let mut trace = 0.0;
            for r in 0..k {
                for s in 0..k {
                    trace += summary.inverse[(r, s)] * fisher_derivatives[t][(s, r)];
                }
            }
            *entry += penalty_weight * trace;
        }
        (
            log_likelihood,
            modified_score,
            fisher,
            fisher_derivatives,
            mean_gram_scale,
        )
    }

    #[test]
    fn cox_quantities_match_direct_risk_set_moments() {
        // For k = 3, `risk_set_pass` computes the linear predictors with scalar dot products.
        // For k = 16 and k = 17, it computes them with a matrix-vector product. The loops for more
        // than 16 features run only for k = 17. The test checks each k with and without weights
        // and offsets.
        for (k, weighted) in [
            (3, false),
            (3, true),
            (16, false),
            (16, true),
            (17, false),
            (17, true),
        ] {
            let data = generated_fixture(80, k);
            let beta: Vec<f64> = (0..k).map(|j| [0.7, -0.4, 0.25][j % 3]).collect();
            let penalty_weight = 0.5;
            let (inputs, weight, offset) = fixture_inputs(&data, weighted);
            let direct = |penalty_weight, beta: &[f64]| {
                direct_cox_quantities(&data, &weight, &offset, penalty_weight, beta)
            };

            let (log_likelihood, modified_score, fisher, derivatives, mean_gram_scale) =
                direct(penalty_weight, &beta);

            // Check the derivatives of the reference Fisher information by finite differences when
            // k = 3.
            if k == 3 {
                let step = 1e-5;
                for t in 0..k {
                    let mut plus = beta.clone();
                    let mut minus = beta.clone();
                    plus[t] += step;
                    minus[t] -= step;
                    let (_, _, fisher_plus, _, _) = direct(0.0, &plus);
                    let (_, _, fisher_minus, _, _) = direct(0.0, &minus);
                    for r in 0..k {
                        for s in 0..k {
                            let numeric =
                                (fisher_plus[(r, s)] - fisher_minus[(r, s)]) / (2.0 * step);
                            let analytic = derivatives[t][(r, s)];
                            assert!(
                                (numeric - analytic).abs() <= 1e-5 * analytic.abs().max(1.0),
                                "dF[{r},{s}]/d beta_{t}: {numeric} vs {analytic}"
                            );
                        }
                    }
                }
            }

            // Evaluate at another beta first so the checked call reuses a workspace holding values
            // from a different beta. `CoxObjective` reuses its workspace in the same way between
            // Newton iterations.
            let mut workspace = CoxWorkspace::new(k);
            cox_quantities(
                &data,
                &inputs,
                penalty_weight,
                &vec![0.1; k],
                &mut workspace,
            )
            .unwrap();
            let quantities =
                cox_quantities(&data, &inputs, penalty_weight, &beta, &mut workspace).unwrap();
            assert!(
                (quantities.log_likelihood - log_likelihood).abs()
                    <= 1e-11 * log_likelihood.abs().max(1.0),
                "{} vs {log_likelihood}",
                quantities.log_likelihood
            );
            let scale = (0..k).map(|r| fisher[(r, r)]).fold(0.0_f64, f64::max);
            let fisher_tolerance = 1e-11 * scale + 64.0 * f64::EPSILON * mean_gram_scale;
            for r in 0..k {
                for s in 0..k {
                    assert!(
                        (quantities.step_matrix[(r, s)] - fisher[(r, s)]).abs() <= fisher_tolerance,
                        "F[{r},{s}]: {} vs {}",
                        quantities.step_matrix[(r, s)],
                        fisher[(r, s)]
                    );
                }
            }
            let score_scale = modified_score
                .iter()
                .fold(0.0_f64, |acc, v| acc.max(v.abs()));
            for (t, (observed, expected)) in quantities
                .modified_score
                .iter()
                .zip(&modified_score)
                .enumerate()
            {
                assert!(
                    (observed - expected).abs() <= 1e-10 * score_scale,
                    "score[{t}]: {observed} vs {expected}"
                );
            }
        }
    }

    #[test]
    fn baseline_hazard_skips_eventless_blocks() {
        let data = block_fixture();
        let inputs = CaseInputs::new(&data, None, None).unwrap();

        let mut workspace = CoxWorkspace::new(2);
        cox_quantities(&data, &inputs, 0.0, &[0.0, 0.0], &mut workspace).unwrap();
        let (unique_times, log_cumulative_hazard) =
            baseline_hazard(&data, &inputs, &workspace.pass);

        assert_eq!(unique_times, vec![2.0, 3.0, 5.0]);
        let expected = [
            1.0 / 6.0,
            1.0 / 6.0 + 1.0 / 4.0,
            1.0 / 6.0 + 1.0 / 4.0 + 1.0,
        ];
        for (i, (actual, expected)) in log_cumulative_hazard.iter().zip(expected).enumerate() {
            assert!(
                (actual.exp() - expected).abs() < 1e-12,
                "index {i}: got {}, expected {expected}",
                actual.exp()
            );
        }
    }

    #[test]
    fn validation_rejects_bad_outcomes() {
        let event = [true, false];
        let time = [1.0, 2.0];

        assert!(matches!(
            validate_survival_data(1, &[true], &[1.0]),
            Err(Error::InvalidDimensions(_))
        ));
        assert!(matches!(
            validate_survival_data(2, &[true], &time),
            Err(Error::InvalidDimensions(_))
        ));
        assert!(matches!(
            validate_survival_data(2, &event, &[1.0, f64::NAN]),
            Err(Error::InvalidInput(_))
        ));
        assert!(matches!(
            validate_survival_data(2, &event, &[1.0, -1.0]),
            Err(Error::InvalidInput(_))
        ));
        assert!(matches!(
            validate_survival_data(2, &[false, false], &time),
            Err(Error::InvalidInput(_))
        ));
    }
}
