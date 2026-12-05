//! Newton-Raphson solver.
use faer::{ColRef, Mat};

use crate::linalg::{has_cancelled_direction, least_squares, spd_quadratic_form_sqrt, spd_solve};
use crate::{Error, Result};

/// Controls for the Newton-Raphson solver.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NewtonOptions {
    /// Maximum number of Newton-Raphson iterations.
    pub max_iterations: usize,
    /// Maximum absolute change in any coefficient per step. Larger steps are scaled down
    /// uniformly.
    pub max_step: f64,
    /// Maximum number of step-halving attempts after a rejected full step. If `0`, every evaluable
    /// full step is accepted even if it decreases the penalized log-likelihood.
    pub max_half_steps: usize,
    /// Convergence tolerance on the largest absolute entry of the modified score (`gtol` in
    /// scipy).
    pub gradient_tolerance: f64,
    /// Convergence tolerance on the largest absolute coefficient change in a Newton step (`xtol`
    /// in scipy).
    pub step_tolerance: f64,
    /// Convergence tolerance on the Newton decrement `sqrt(U' I^-1 U)`, where `U` is the modified
    /// score and `I` is the Fisher information.
    ///
    /// Equivalently, this is the length of the Fisher-scoring step `I^-1 U` in Wald standard-error
    /// units (its Mahalanobis norm under the asymptotic covariance `I^-1`). For example, a
    /// `decrement_tolerance` of `1e-4` means the Fisher-scoring step moves every coefficient by at
    /// most `1e-4` standard errors. Because this quantity is dimensionless, it does not grow with
    /// sample size or feature scale the way `gradient_tolerance` does.
    ///
    /// Convergence occurs when the step matrix is positive definite and not cancelled, the largest
    /// absolute coefficient step is below `step_tolerance` (with the induced linear-predictor step
    /// also small), and either the largest absolute score is below `gradient_tolerance` or the
    /// Newton decrement is below `decrement_tolerance`. Set to `0.0` to disable.
    pub decrement_tolerance: f64,
}

impl NewtonOptions {
    pub(crate) fn validate(self) -> Result<()> {
        if self.max_iterations == 0 {
            return Err(Error::InvalidInput(
                "max_iterations must be positive".into(),
            ));
        }
        if !self.max_step.is_finite() || self.max_step < 0.0 {
            return Err(Error::InvalidInput(
                "max_step must be finite and nonnegative".into(),
            ));
        }
        if !self.gradient_tolerance.is_finite() || self.gradient_tolerance < 0.0 {
            return Err(Error::InvalidInput(
                "gradient_tolerance must be finite and nonnegative".into(),
            ));
        }
        if !self.step_tolerance.is_finite() || self.step_tolerance < 0.0 {
            return Err(Error::InvalidInput(
                "step_tolerance must be finite and nonnegative".into(),
            ));
        }
        if !self.decrement_tolerance.is_finite() || self.decrement_tolerance < 0.0 {
            return Err(Error::InvalidInput(
                "decrement_tolerance must be finite and nonnegative".into(),
            ));
        }
        Ok(())
    }
}

/// Final status of a fit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FitStatus {
    Converged,
    /// Step halving could not find a step that improved the penalized log-likelihood (including
    /// trial steps where evaluation failed).
    StepHalvingFailed,
    /// Failed to converge within the iteration limit.
    MaximumIterations,
}

impl FitStatus {
    #[must_use]
    pub const fn is_converged(self) -> bool {
        matches!(self, Self::Converged)
    }
}

#[derive(Debug, Clone)]
pub(crate) struct IterationQuantities {
    pub(crate) log_likelihood: f64,
    /// Sum of magnitudes of the terms forming `log_likelihood` before cancellation, used to
    /// estimate its floating-point rounding error.
    pub(crate) log_likelihood_scale: f64,
    pub(crate) modified_score: Vec<f64>,
    /// The matrix of the Newton system `step_matrix @ delta = modified_score`.
    pub(crate) step_matrix: Mat<f64>,
    /// The Fisher information, when it differs from `step_matrix`.
    pub(crate) information: Option<Mat<f64>>,
    /// Diagonal of `X.T @ diag(w) @ X`, the first term of the Cox information. The solvers use it
    /// to detect cancellation in `step_matrix`.
    pub(crate) gram_diagonal: Option<Vec<f64>>,
}

impl IterationQuantities {
    /// Returns true when `step_matrix` has no correct digits in some direction. The Newton step is
    /// rounding noise at such a point, so the solvers do not accept convergence there.
    pub(crate) fn step_matrix_cancelled(&self) -> bool {
        has_cancelled_direction(&self.step_matrix, self.gram_diagonal.as_deref())
    }

    /// Returns the Fisher information matrix (falling back to `step_matrix` when they coincide).
    pub(crate) fn fisher_information(&self) -> &Mat<f64> {
        self.information.as_ref().unwrap_or(&self.step_matrix)
    }
}

/// Objective maximized by [`newton_raphson`].
pub(crate) trait Objective {
    fn evaluate(&mut self, beta: &[f64]) -> Result<IterationQuantities>;

    /// Returns true when moving parameters by `delta` changes the linear predictor by at least
    /// `limit`, guarding against false convergence on rescaled separated designs.
    fn linear_predictor_step_exceeds(&self, _delta: &[f64], _limit: f64) -> bool {
        false
    }
}

impl<O: Objective + ?Sized> Objective for &mut O {
    fn evaluate(&mut self, beta: &[f64]) -> Result<IterationQuantities> {
        (**self).evaluate(beta)
    }

    fn linear_predictor_step_exceeds(&self, delta: &[f64], limit: f64) -> bool {
        (**self).linear_predictor_step_exceeds(delta, limit)
    }
}

#[derive(Debug, Clone)]
pub(crate) struct NewtonResult {
    pub(crate) beta: Vec<f64>,
    pub(crate) quantities: IterationQuantities,
    pub(crate) iterations: usize,
    pub(crate) status: FitStatus,
}

/// Solves with `spd_solve`, or with `least_squares` when `step_matrix` is not positive definite.
/// Returns `(delta, is_spd)`.
fn solve_newton_step(step_matrix: &Mat<f64>, modified_score: &[f64]) -> Result<(Vec<f64>, bool)> {
    match spd_solve(step_matrix, modified_score) {
        Ok(delta) => Ok((delta, true)),
        Err(Error::NotPositiveDefinite) => {
            let delta = least_squares(step_matrix, ColRef::from_slice(modified_score).as_mat())?;
            Ok((delta.col(0).iter().copied().collect(), false))
        },
        Err(error) => Err(error),
    }
}

/// Scale-invariant upper bound on the linear-predictor step at convergence.
///
/// Under unpenalized separation or monotone likelihood, a Newton step moves active linear
/// predictors by at least `~1.0` regardless of how predictors are rescaled, even when rescaling
/// shrinks the raw coefficient step below `step_tolerance`. A `1e-2` bound rejects separation at
/// any feature scale without tightening `step_tolerance` on well-conditioned high-dimensional fits.
const MAX_CONVERGED_LINEAR_PREDICTOR_STEP: f64 = 1e-2;

/// Maximizes a log-likelihood by Newton-Raphson with step clamping and step halving.
///
/// The result always contains the last accepted beta and quantities.
pub(crate) fn newton_raphson(
    options: NewtonOptions,
    mut beta: Vec<f64>,
    mut objective: impl Objective,
) -> Result<NewtonResult> {
    let mut quantities = objective.evaluate(&beta)?;

    // inclusive so that the loop checks convergence after the last update
    for iteration in 0..=options.max_iterations {
        let (mut delta, step_is_spd) =
            solve_newton_step(&quantities.step_matrix, &quantities.modified_score)?;
        let max_score = max_abs(&quantities.modified_score);
        let max_delta = max_abs(&delta);

        let score_converged = max_score < options.gradient_tolerance;
        if step_is_spd
            && max_delta < options.step_tolerance
            && (score_converged || options.decrement_tolerance > 0.0)
            && !quantities.step_matrix_cancelled()
            && (score_converged
                || spd_quadratic_form_sqrt(
                    quantities.fisher_information(),
                    &quantities.modified_score,
                )
                .is_some_and(|value| value < options.decrement_tolerance))
            && !objective.linear_predictor_step_exceeds(&delta, MAX_CONVERGED_LINEAR_PREDICTOR_STEP)
        {
            return Ok(NewtonResult {
                beta,
                quantities,
                iterations: iteration,
                status: FitStatus::Converged,
            });
        }
        if iteration == options.max_iterations {
            break;
        }

        let clamped = max_delta > options.max_step;
        if clamped {
            let scale = options.max_step / max_delta;
            for value in &mut delta {
                *value *= scale;
            }
        }

        let acceptance = TrialAcceptance::new(&quantities, &delta, clamped, options.max_step);

        // A trial step can fail to evaluate (for example, when fitted probabilities saturate near
        // 0 or 1) even when a shorter step succeeds, so treat evaluation errors like a decreased
        // log-likelihood.
        let mut beta_new: Vec<f64> = beta.iter().zip(&delta).map(|(b, d)| b + d).collect();
        let beta_changed = beta_new != beta;
        if let Ok(quantities_new) = objective.evaluate(&beta_new)
            && (acceptance.accepts(&quantities_new, beta_changed, 1.0)
                || options.max_half_steps == 0)
        {
            beta = beta_new;
            quantities = quantities_new;
            continue;
        }

        let mut accepted = false;
        let mut step_factor = 0.5;
        for _ in 0..options.max_half_steps {
            for ((new, &old), &step) in beta_new.iter_mut().zip(&beta).zip(&delta) {
                *new = old + step_factor * step;
            }
            let beta_changed = beta_new != beta;
            if let Ok(quantities_new) = objective.evaluate(&beta_new)
                && acceptance.accepts(&quantities_new, beta_changed, step_factor)
            {
                beta = beta_new;
                quantities = quantities_new;
                accepted = true;
                break;
            }
            step_factor *= 0.5;
        }
        if !accepted {
            return Ok(NewtonResult {
                beta,
                quantities,
                iterations: iteration,
                status: FitStatus::StepHalvingFailed,
            });
        }
    }
    Ok(NewtonResult {
        beta,
        quantities,
        iterations: options.max_iterations,
        status: FitStatus::MaximumIterations,
    })
}

/// Line-search acceptance rule for a Newton step.
///
/// Accepts any strict increase in log-likelihood. When the trial log-likelihood ties or dips
/// within floating-point rounding noise (~8 to 16 ULPs of the pre-cancellation scale), falls back
/// to the approximate Armijo condition of Hager & Zhang (2005): the trapezoidal estimate of the
/// log-likelihood change along `delta` must stay strongly positive (`trial_g >= -0.5 * old_g`).
struct TrialAcceptance<'a> {
    current_ll: f64,
    delta: &'a [f64],
    directional_derivative: f64,
    rounding_error: f64,
    clamped: bool,
    allow_zero_step: bool,
    valid_ascent: bool,
}

impl<'a> TrialAcceptance<'a> {
    fn new(current: &IterationQuantities, delta: &'a [f64], clamped: bool, max_step: f64) -> Self {
        let directional_derivative = dot(&current.modified_score, delta);
        let ll_scale = current
            .log_likelihood_scale
            .max(current.log_likelihood.abs());
        let rounding_error = 8.0 * f64::EPSILON * ll_scale;
        let valid_ascent = current.log_likelihood.is_finite()
            && ll_scale.is_finite()
            && directional_derivative > 0.0;
        Self {
            current_ll: current.log_likelihood,
            delta,
            directional_derivative,
            rounding_error,
            clamped,
            allow_zero_step: max_step == 0.0,
            valid_ascent,
        }
    }

    fn accepts(&self, trial: &IterationQuantities, beta_changed: bool, step_factor: f64) -> bool {
        if trial.log_likelihood > self.current_ll {
            return true;
        }
        if !beta_changed {
            return self.allow_zero_step && trial.log_likelihood >= self.current_ll;
        }
        if !self.valid_ascent {
            return false;
        }
        let within_rounding = trial.log_likelihood >= self.current_ll
            || (!self.clamped
                && 0.5 * step_factor * self.directional_derivative <= self.rounding_error
                && self.current_ll - trial.log_likelihood <= self.rounding_error);
        within_rounding && self.makes_progress(trial)
    }

    /// Checks that the trapezoidal estimate of the log-likelihood change along `delta` stays
    /// strongly positive (`trial_g >= -0.5 * old_g`), rejecting overshoots across the optimum
    /// while accepting both under-relaxed steps and ascending steps whose curvature shrinks.
    fn makes_progress(&self, trial: &IterationQuantities) -> bool {
        let trial_directional_derivative = dot(&trial.modified_score, self.delta);
        trial_directional_derivative.is_finite()
            && trial_directional_derivative >= -0.5 * self.directional_derivative
    }
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn max_abs(values: &[f64]) -> f64 {
    values.iter().fold(0.0, |maximum, &value| {
        if value.is_nan() {
            f64::INFINITY
        } else {
            maximum.max(value.abs())
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::mat;

    struct FnObjective<F>(F);

    impl<F> Objective for FnObjective<F>
    where
        F: FnMut(&[f64]) -> Result<IterationQuantities>,
    {
        fn evaluate(&mut self, beta: &[f64]) -> Result<IterationQuantities> {
            (self.0)(beta)
        }
    }

    fn run_fn(
        options: NewtonOptions,
        beta: Vec<f64>,
        f: impl FnMut(&[f64]) -> Result<IterationQuantities>,
    ) -> Result<NewtonResult> {
        newton_raphson(options, beta, FnObjective(f))
    }

    fn scalar_quantities(ll: f64, scale: f64, score: f64, curvature: f64) -> IterationQuantities {
        IterationQuantities {
            log_likelihood: ll,
            log_likelihood_scale: scale,
            modified_score: vec![score],
            step_matrix: mat![[curvature]],
            information: None,
            gram_diagonal: None,
        }
    }

    fn default_test_options() -> NewtonOptions {
        NewtonOptions {
            max_iterations: 5,
            max_step: 5.0,
            max_half_steps: 5,
            gradient_tolerance: 1e-8,
            step_tolerance: 1e-3,
            decrement_tolerance: 0.0,
        }
    }

    #[test]
    fn newton_options_validation() {
        let good_options = NewtonOptions {
            max_iterations: 25,
            max_step: 5.0,
            max_half_steps: 5,
            gradient_tolerance: 1e-6,
            step_tolerance: 1e-6,
            decrement_tolerance: 0.0,
        };
        assert_eq!(good_options.validate(), Ok(()));

        for bad_options in [
            NewtonOptions {
                max_iterations: 0,
                ..good_options
            },
            NewtonOptions {
                max_step: f64::NAN,
                ..good_options
            },
            NewtonOptions {
                gradient_tolerance: -1e-6,
                ..good_options
            },
            NewtonOptions {
                step_tolerance: f64::INFINITY,
                ..good_options
            },
            NewtonOptions {
                decrement_tolerance: -1e-6,
                ..good_options
            },
            NewtonOptions {
                decrement_tolerance: f64::NAN,
                ..good_options
            },
            NewtonOptions {
                decrement_tolerance: f64::INFINITY,
                ..good_options
            },
            NewtonOptions {
                decrement_tolerance: f64::NEG_INFINITY,
                ..good_options
            },
        ] {
            assert!(matches!(
                bad_options.validate(),
                Err(Error::InvalidInput(_))
            ));
        }
        assert_eq!(
            NewtonOptions {
                decrement_tolerance: 1e-4,
                ..good_options
            }
            .validate(),
            Ok(())
        );
    }

    #[test]
    fn max_abs_treats_nan_as_infinite() {
        assert_eq!(max_abs(&[1.0, f64::NAN, 2.0]), f64::INFINITY);
    }

    #[test]
    fn step_below_loglik_resolution_is_taken_without_line_search() {
        // The gain is below f64 resolution. Every trial evaluates lower than the current point.
        let result = run_fn(default_test_options(), vec![0.0], |beta| {
            let ll = if beta[0] == 0.0 { -1e6 } else { -1e6 - 1e-9 };
            Ok(scalar_quantities(ll, 1e6, 1e-6 - beta[0], 1.0))
        })
        .unwrap();
        assert_eq!(result.status, FitStatus::Converged);
        assert_eq!(result.beta, vec![1e-6]);
    }

    #[test]
    fn rounding_noise_step_accepted_immediately_and_large_loss_rejected() {
        // At ll = -1e6, 8 * EPSILON * |ll| ~= 1.78e-9 (~15 ULP).
        // With score = 1.5e-5 and I = 1, predicted_gain = 1.125e-10 (~1 ULP > 0.5 ULP), so
        // `ll + predicted_gain != ll`, yet both the gain and a 1e-9 dip are within rounding error.
        // A 1e-6 loss exceeds rounding error and must still be rejected.
        for (loss, expected_status, expected_beta, expected_evals) in [
            (1e-9, FitStatus::Converged, 1.5e-5, 2),
            (1e-6, FitStatus::StepHalvingFailed, 0.0, 7),
        ] {
            let mut evals = 0;
            let result = run_fn(default_test_options(), vec![0.0], |beta| {
                evals += 1;
                let ll = if beta[0] == 0.0 { -1e6 } else { -1e6 - loss };
                Ok(scalar_quantities(ll, 1e6, 1.5e-5 - beta[0], 1.0))
            })
            .unwrap();
            assert_eq!(result.status, expected_status);
            assert_eq!(result.beta, vec![expected_beta]);
            assert_eq!(evals, expected_evals);
        }

        // If predicted_gain itself exceeds rounding error (here 0.5 * 1e-4^2 * 1e4 = 5e-5 >> 1.78e-9),
        // even a 1e-9 dip is not excused as rounding noise.
        let options = NewtonOptions {
            max_half_steps: 2,
            ..default_test_options()
        };
        let large_gain = run_fn(options, vec![0.0], |beta| {
            let ll = if beta[0] == 0.0 { -1e6 } else { -1e6 - 1e-9 };
            Ok(scalar_quantities(ll, 1e6, 1.0 - 1e4 * beta[0], 1e4))
        })
        .unwrap();
        assert_eq!(large_gain.status, FitStatus::StepHalvingFailed);
        assert_eq!(large_gain.beta, vec![0.0]);

        // A non-ascent step (directional_derivative <= 0) is never excused as rounding noise.
        let descent = run_fn(options, vec![0.0], |beta| {
            let ll = if beta[0] == 0.0 { -1e6 } else { -1e6 - 1e-10 };
            Ok(scalar_quantities(ll, 1e6, 1e-5, -1.0))
        })
        .unwrap();
        assert_eq!(descent.status, FitStatus::StepHalvingFailed);
        assert_eq!(descent.beta, vec![0.0]);
    }

    #[test]
    fn singular_step_matrix_falls_back_to_least_squares_step() {
        let options = NewtonOptions {
            max_iterations: 1,
            max_half_steps: 0,
            gradient_tolerance: 0.0,
            step_tolerance: 0.0,
            ..default_test_options()
        };
        let result = run_fn(options, vec![0.0; 2], |_| {
            Ok(IterationQuantities {
                log_likelihood: 0.0,
                log_likelihood_scale: 0.0,
                modified_score: vec![1.0, 1.0],
                step_matrix: mat![[1.0, 1.0], [1.0, 1.0]],
                information: None,
                gram_diagonal: None,
            })
        })
        .unwrap();

        assert_eq!(result.status, FitStatus::MaximumIterations);
        for beta in result.beta {
            assert!((beta - 0.5).abs() < 1e-12);
        }
    }

    #[test]
    fn non_spd_step_matrix_never_converges_on_zero_least_squares_step() {
        // A zero step matrix makes least_squares return delta = 0. Even if max_score < gtol, the
        // solver must not declare convergence because the step matrix is not positive definite.
        let result = run_fn(default_test_options(), vec![100.0], |_| {
            Ok(scalar_quantities(-1000.0, 1000.0, -1e-10, 0.0))
        })
        .unwrap();
        assert_eq!(result.status, FitStatus::StepHalvingFailed);
        assert_eq!(result.iterations, 0);
    }

    #[test]
    fn evaluation_error_at_trial_point_rejects_the_step() {
        // The step matrix is half the curvature, so the full step moves beta to 2 where evaluation
        // fails, while the half step lands on the maximum at beta = 1. With `max_half_steps = 0`,
        // the fit returns `StepHalvingFailed` at beta = 0.
        for (max_half_steps, expected_status, expected_beta) in [
            (2, FitStatus::Converged, 1.0),
            (0, FitStatus::StepHalvingFailed, 0.0),
        ] {
            let options = NewtonOptions {
                max_half_steps,
                step_tolerance: 1e-8,
                ..default_test_options()
            };
            let result = run_fn(options, vec![0.0], |beta| {
                if beta[0] > 1.5 {
                    return Err(Error::RankDeficient {
                        rank: 0,
                        required: 1,
                    });
                }
                let ll = -(beta[0] - 1.0).powi(2);
                Ok(scalar_quantities(ll, ll.abs(), 2.0 * (1.0 - beta[0]), 1.0))
            })
            .unwrap();
            assert_eq!(result.status, expected_status);
            assert_eq!(result.beta, vec![expected_beta]);
        }
    }

    #[test]
    fn step_halving_failure_returns_last_accepted_state() {
        let options = NewtonOptions {
            max_iterations: 1,
            max_half_steps: 2,
            gradient_tolerance: 0.0,
            step_tolerance: 0.0,
            ..default_test_options()
        };
        let result = run_fn(options, vec![0.0], |beta| {
            let ll = if beta[0] == 0.0 { 0.0 } else { -1.0 };
            Ok(scalar_quantities(ll, ll.abs(), 1.0, 1.0))
        })
        .unwrap();
        assert_eq!(result.status, FitStatus::StepHalvingFailed);
        assert_eq!(result.beta, vec![0.0]);
        assert_eq!(result.quantities.log_likelihood, 0.0_f64);
    }

    #[test]
    fn decrement_tolerance_converges_when_gradient_exceeds_gtol() {
        // Large curvature (I = 1e6): score = 0.5 exceeds gtol = 1e-8, but step = 5e-7 < xtol
        // and decrement = 0.5 / 1e3 = 5e-4 < decrement_tolerance = 1e-3.
        let mut evals = 0;
        let options = NewtonOptions {
            step_tolerance: 1e-4,
            decrement_tolerance: 1e-3,
            ..default_test_options()
        };
        let result = run_fn(options, vec![0.0], |_| {
            evals += 1;
            Ok(scalar_quantities(-1e5, 1e5, 0.5, 1e6))
        })
        .unwrap();
        assert_eq!(result.status, FitStatus::Converged);
        assert_eq!(result.iterations, 0);
        assert_eq!(evals, 1);
    }

    #[test]
    fn decrement_tolerance_requires_step_below_xtol() {
        // Models unpenalized separation: score = 1e-8 and I = 1e-8 give a tiny decrement
        // (1e-4 < 1e-3), but delta = 1.0 exceeds xtol = 1e-4, so the solver must not converge.
        let options = NewtonOptions {
            max_iterations: 1,
            max_half_steps: 0,
            gradient_tolerance: 0.0,
            step_tolerance: 1e-4,
            decrement_tolerance: 1e-3,
            ..default_test_options()
        };
        let result = run_fn(options, vec![0.0], |_| {
            Ok(scalar_quantities(0.0, 0.0, 1e-8, 1e-8))
        })
        .unwrap();
        assert_eq!(result.status, FitStatus::MaximumIterations);
    }

    #[test]
    fn decrement_tolerance_uses_information_not_step_matrix() {
        // step_matrix = 100, information = 1, score = 5e-4:
        // delta = 5e-6 < xtol = 1e-4, and step-matrix decrement = 5e-5 < 1e-4,
        // but true Fisher decrement = 5e-4 > 1e-4.
        let run = |decrement_tolerance| {
            let options = NewtonOptions {
                max_iterations: 1,
                max_half_steps: 0,
                gradient_tolerance: 0.0,
                step_tolerance: 1e-4,
                decrement_tolerance,
                ..default_test_options()
            };
            run_fn(options, vec![0.0], |_| {
                Ok(IterationQuantities {
                    log_likelihood: 0.0,
                    log_likelihood_scale: 0.0,
                    modified_score: vec![5e-4],
                    step_matrix: mat![[100.0]],
                    information: Some(mat![[1.0]]),
                    gram_diagonal: None,
                })
            })
            .unwrap()
        };
        assert_eq!(run(1e-4).status, FitStatus::MaximumIterations);
        assert_eq!(run(1e-3).status, FitStatus::Converged);
    }

    #[test]
    fn decrement_tolerance_ignores_singular_or_cancelled_information() {
        let base_options = NewtonOptions {
            max_iterations: 1,
            max_half_steps: 0,
            gradient_tolerance: 0.0,
            step_tolerance: 1.0,
            decrement_tolerance: 1.0,
            ..default_test_options()
        };
        // Singular step matrix falls back to least squares, so decrement is unavailable.
        let singular_step = run_fn(base_options, vec![0.0; 2], |_| {
            Ok(IterationQuantities {
                log_likelihood: 0.0,
                log_likelihood_scale: 0.0,
                modified_score: vec![1e-6, 1e-6],
                step_matrix: mat![[1.0, 1.0], [1.0, 1.0]],
                information: None,
                gram_diagonal: None,
            })
        })
        .unwrap();
        assert_eq!(singular_step.status, FitStatus::MaximumIterations);

        // Singular Fisher information with SPD step matrix must not converge via decrement.
        let singular_info = run_fn(base_options, vec![0.0; 2], |_| {
            Ok(IterationQuantities {
                log_likelihood: 0.0,
                log_likelihood_scale: 0.0,
                modified_score: vec![1e-6, 1e-6],
                step_matrix: mat![[2.0, 1.0], [1.0, 2.0]],
                information: Some(mat![[1.0, 1.0], [1.0, 1.0]]),
                gram_diagonal: None,
            })
        })
        .unwrap();
        assert_eq!(singular_info.status, FitStatus::MaximumIterations);

        // Cancelled information matrix must not converge via decrement.
        let cancelled = run_fn(base_options, vec![0.0], |_| {
            Ok(IterationQuantities {
                log_likelihood: 0.0,
                log_likelihood_scale: 0.0,
                modified_score: vec![1e-12],
                step_matrix: mat![[1e-17]],
                information: None,
                gram_diagonal: Some(vec![1.0]),
            })
        })
        .unwrap();
        assert_eq!(cancelled.status, FitStatus::MaximumIterations);
    }

    #[test]
    fn rounding_noise_rejects_overshoot_and_accepts_half_step() {
        let options = NewtonOptions {
            gradient_tolerance: 1e-10,
            ..default_test_options()
        };
        // Curvature is 2x the step matrix, so the full step jumps from 0 to 2e-6 across the
        // optimum at 1e-6 with negated directional derivative. The rounding-noise rule must reject
        // the full step and accept the half step at 1e-6.
        let result = run_fn(options, vec![0.0], |beta| {
            let ll = if beta[0] == 0.0 { -1e6 } else { -1e6 - 1e-9 };
            Ok(scalar_quantities(ll, 1e6, 2.0 * (1e-6 - beta[0]), 1.0))
        })
        .unwrap();
        assert_eq!(result.status, FitStatus::Converged);
        assert_eq!(result.iterations, 1);
        assert!((result.beta[0] - 1e-6).abs() < 1e-15);

        // Mild overshoot (1.9x curvature) reverses the directional derivative past -0.5 * old_g
        // and must halve on both a dip (iter 0) and an exact tie (subsequent iterations).
        let mild_options = NewtonOptions {
            max_iterations: 10,
            ..options
        };
        let mild_overshoot = run_fn(mild_options, vec![0.0], |beta| {
            let ll = if beta[0] == 0.0 { -1e6 } else { -1e6 - 1e-9 };
            Ok(scalar_quantities(ll, 1e6, 1.9 * (1e-6 - beta[0]), 1.0))
        })
        .unwrap();
        assert_eq!(mild_overshoot.status, FitStatus::Converged);
        assert!(mild_overshoot.iterations <= 5);
        assert!((mild_overshoot.beta[0] - 1e-6).abs() < 1e-10);
    }

    #[test]
    fn rounding_noise_allows_under_relaxed_step() {
        // Curvature is 0.4x the step matrix, so each full step moves 40% of the way to the
        // optimum while keeping the directional derivative positive.
        let options = NewtonOptions {
            max_iterations: 30,
            gradient_tolerance: 1e-10,
            ..default_test_options()
        };
        let result = run_fn(options, vec![0.0], |beta| {
            let ll = -1e6 - 1e-4 * beta[0];
            Ok(scalar_quantities(ll, 1e6, 0.4 * (1e-6 - beta[0]), 1.0))
        })
        .unwrap();
        assert_eq!(result.status, FitStatus::Converged);
        assert!((result.beta[0] - 1e-6).abs() < 1e-9);
    }

    #[test]
    fn rounding_noise_uses_pre_cancellation_log_likelihood_scale() {
        // With ll = -0.5, 8 * EPSILON * |ll| ~= 8.88e-16 < 2e-15, while
        // 8 * EPSILON * 20.0 ~= 3.55e-14 > 2e-15. Also exercises max_delta (1e-8) > xtol (1e-10).
        let options = NewtonOptions {
            gradient_tolerance: 1e-12,
            step_tolerance: 1e-10,
            ..default_test_options()
        };
        for (scale, expected_status) in [
            (20.0, FitStatus::Converged),
            (0.5, FitStatus::StepHalvingFailed),
        ] {
            let result = run_fn(options, vec![0.0], |beta| {
                let ll = if beta[0] == 0.0 { -0.5 } else { -0.5 - 2e-15 };
                Ok(scalar_quantities(ll, scale, 1e-8 - beta[0], 1.0))
            })
            .unwrap();
            assert_eq!(result.status, expected_status);
        }
    }
}
