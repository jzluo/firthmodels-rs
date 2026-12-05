mod distributions;
mod lrt;
mod profile_ci;
mod wald;

use faer::Mat;

pub use lrt::LrtResult;
pub use profile_ci::{ProfileBound, ProfileOptions, Tail};

use crate::Result;
use crate::linalg::{cholesky_factor_logdet, has_cancelled_direction};
use crate::solver::{FitStatus, IterationQuantities, NewtonResult};
use wald::{WaldSummary, wald_confidence_intervals, wald_log10_p_values, wald_summary};

/// Status of a penalized likelihood ratio test or a profile likelihood bound.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum InferenceStatus {
    /// Converged with finite log-likelihoods.
    Valid,
    /// The full fit did not converge.
    FullFitNonconvergence,
    /// The constrained LRT fit did not converge.
    ConstrainedFitNonconvergence,
    /// A log-likelihood was non-finite. A profile bound also has this status when the score or the
    /// step matrix at an iterate is non-finite.
    NonFiniteLikelihood,
    /// The profile iteration did not converge within the iteration limit. A bound also has this
    /// status when a linear solve fails or an evaluation returns an error other than `NonFinite`.
    ProfileBoundNonconvergence,
    /// The profile iteration ended on the opposite side of the point estimate.
    ProfileBoundWrongSide,
}

impl InferenceStatus {
    #[must_use]
    pub const fn is_valid(self) -> bool {
        matches!(self, Self::Valid)
    }
}

/// A penalized estimate and its Wald inference. `LogisticFit` and `CoxFit` each store one. The
/// methods for likelihood ratio tests and profile bounds call a closure to evaluate the model.
#[derive(Debug)]
pub(crate) struct Estimate {
    pub(crate) beta: Vec<f64>,
    pub(crate) log_likelihood: f64,
    /// Newton decrement `sqrt(U' I^-1 U)` at `beta`, when `I` is positive definite and not
    /// cancelled.
    pub(crate) newton_decrement: Option<f64>,
    /// The Fisher information at `beta`.
    information: Mat<f64>,
    /// The inverse of `information` in row-major order.
    pub(crate) covariance: Option<Vec<f64>>,
    pub(crate) standard_errors: Vec<f64>,
    pub(crate) p_values: Vec<f64>,
    pub(crate) iterations: usize,
    pub(crate) status: FitStatus,
}

impl Estimate {
    pub(crate) fn new(result: NewtonResult) -> Self {
        let IterationQuantities {
            log_likelihood,
            modified_score,
            step_matrix,
            information,
            gram_diagonal,
            ..
        } = result.quantities;
        // Wald inference and the Newton decrement use the Fisher information, not the step matrix.
        let information = information.unwrap_or(step_matrix);
        // A converged fit already checked cancellation in `newton_raphson`.
        let cancelled = !result.status.is_converged()
            && has_cancelled_direction(&information, gram_diagonal.as_deref());
        let factor = (!cancelled)
            .then(|| cholesky_factor_logdet(&information).ok())
            .flatten();
        let newton_decrement = factor
            .as_ref()
            .and_then(|factor| factor.inverse_quadratic_form_sqrt(&modified_score));
        let WaldSummary {
            covariance,
            standard_errors,
            p_values,
        } = wald_summary(
            &result.beta,
            factor.as_ref().filter(|_| result.status.is_converged()),
        );
        Self {
            beta: result.beta,
            log_likelihood,
            newton_decrement,
            information,
            covariance,
            standard_errors,
            p_values,
            iterations: result.iterations,
            status: result.status,
        }
    }

    pub(crate) fn log10_p_values(&self) -> Vec<f64> {
        wald_log10_p_values(&self.beta, &self.standard_errors)
    }

    pub(crate) fn wald_confidence_intervals(&self, alpha: f64) -> Result<Vec<[f64; 2]>> {
        wald_confidence_intervals(&self.beta, &self.standard_errors, alpha)
    }
}
