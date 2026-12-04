//! Newton-Raphson solver.
use faer::{ColRef, Mat};

use crate::linalg::{
    has_cancelled_direction, least_squares, spd_quadratic_form_sqrt, spd_solve_with_decrement,
};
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
    /// Convergence occurs when the largest absolute step is below `step_tolerance` and either the
    /// largest absolute score is below `gradient_tolerance` or the Newton decrement is below
    /// `decrement_tolerance`. Set to `0.0` to disable.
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
        self.gram_diagonal
            .as_deref()
            .is_some_and(|diagonal| has_cancelled_direction(&self.step_matrix, diagonal))
    }
}

#[derive(Debug, Clone)]
pub(crate) struct NewtonResult {
    pub(crate) beta: Vec<f64>,
    pub(crate) quantities: IterationQuantities,
    pub(crate) iterations: usize,
    pub(crate) status: FitStatus,
}

/// Solves with `spd_solve_with_decrement`, or with `least_squares` when the step matrix is not
/// positive definite. Returns `(delta, step_decrement)` where `step_decrement` is
/// `Some(||L^-1 U||_2)` when the Cholesky solve succeeds.
fn solve_newton_step(
    step_matrix: &Mat<f64>,
    modified_score: &[f64],
) -> Result<(Vec<f64>, Option<f64>)> {
    match spd_solve_with_decrement(step_matrix, modified_score) {
        Ok(result) => Ok(result),
        Err(Error::NotPositiveDefinite) => {
            let delta = least_squares(step_matrix, ColRef::from_slice(modified_score).as_mat())?;
            Ok((delta.col(0).iter().copied().collect(), None))
        },
        Err(error) => Err(error),
    }
}

/// Maximizes a log-likelihood by Newton-Raphson with step clamping and step halving.
///
/// The result always contains the last accepted beta and quantities.
pub(crate) fn newton_raphson(
    options: NewtonOptions,
    mut beta: Vec<f64>,
    mut compute_quantities: impl FnMut(&[f64]) -> Result<IterationQuantities>,
) -> Result<NewtonResult> {
    let mut quantities = compute_quantities(&beta)?;

    // inclusive so that the loop checks convergence after the last update
    for iteration in 0..=options.max_iterations {
        let (mut delta, step_decrement) =
            solve_newton_step(&quantities.step_matrix, &quantities.modified_score)?;
        let max_score = max_abs(&quantities.modified_score);
        let max_delta = max_abs(&delta);

        let predicted_gain: f64 = quantities
            .modified_score
            .iter()
            .zip(&delta)
            .map(|(s, d)| 0.5 * s * d)
            .sum();
        // Near the optimum, both the expected gain and the observed change in log-likelihood can
        // fall within floating-point evaluation noise (~8 to 16 ULPs of `|log_likelihood|`). When a
        // small ascent step (`max_delta < step_tolerance`) has predicted gain within that noise
        // floor, accept the full step as long as any observed decrease is also within that floor.
        let rounding_error = 8.0 * f64::EPSILON * quantities.log_likelihood.abs();
        let allow_rounding_dip = max_delta < options.step_tolerance
            && quantities.log_likelihood.is_finite()
            && predicted_gain > 0.0
            && predicted_gain <= rounding_error;

        let cancelled = quantities.step_matrix_cancelled();
        let score_converged = max_score < options.gradient_tolerance;
        let decrement_converged = !score_converged
            && options.decrement_tolerance > 0.0
            && max_delta < options.step_tolerance
            && !cancelled
            && {
                let decrement = match &quantities.information {
                    Some(information) => {
                        spd_quadratic_form_sqrt(information, &quantities.modified_score)
                    },
                    None => step_decrement,
                };
                decrement.is_some_and(|value| value < options.decrement_tolerance)
            };

        if max_delta < options.step_tolerance
            && !cancelled
            && (score_converged || decrement_converged)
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

        if max_delta > options.max_step {
            let scale = options.max_step / max_delta;
            for value in &mut delta {
                *value *= scale;
            }
        }

        // A trial step can fail to evaluate (for example, when fitted probabilities saturate near
        // 0 or 1) even when a shorter step succeeds, so treat evaluation errors like a decreased
        // log-likelihood.
        let mut beta_new: Vec<f64> = beta.iter().zip(&delta).map(|(b, d)| b + d).collect();
        if let Ok(quantities_new) = compute_quantities(&beta_new)
            && (quantities_new.log_likelihood >= quantities.log_likelihood
                || (allow_rounding_dip
                    && quantities.log_likelihood - quantities_new.log_likelihood <= rounding_error)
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
            if let Ok(quantities_new) = compute_quantities(&beta_new)
                && quantities_new.log_likelihood >= quantities.log_likelihood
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

        let zero_max_iter = NewtonOptions {
            max_iterations: 0,
            ..good_options
        };
        assert!(matches!(
            zero_max_iter.validate(),
            Err(Error::InvalidInput(_))
        ));

        let nan_options = NewtonOptions {
            max_step: f64::NAN,
            ..good_options
        };
        assert!(matches!(
            nan_options.validate(),
            Err(Error::InvalidInput(_))
        ));

        let negative_tolerance = NewtonOptions {
            gradient_tolerance: -1e-6,
            ..good_options
        };
        assert!(matches!(
            negative_tolerance.validate(),
            Err(Error::InvalidInput(_))
        ));

        let infinite_step_tolerance = NewtonOptions {
            step_tolerance: f64::INFINITY,
            ..good_options
        };
        assert!(matches!(
            infinite_step_tolerance.validate(),
            Err(Error::InvalidInput(_))
        ));

        for bad in [-1e-6, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let options = NewtonOptions {
                decrement_tolerance: bad,
                ..good_options
            };
            assert!(matches!(options.validate(), Err(Error::InvalidInput(_))));
        }
        let positive_decrement = NewtonOptions {
            decrement_tolerance: 1e-4,
            ..good_options
        };
        assert_eq!(positive_decrement.validate(), Ok(()));
    }

    #[test]
    fn max_abs_treats_nan_as_infinite() {
        assert_eq!(max_abs(&[1.0, f64::NAN, 2.0]), f64::INFINITY);
    }

    #[test]
    fn step_below_loglik_resolution_is_taken_without_line_search() {
        // The gain is below f64 resolution. Every trial evaluates lower than the current point.
        let result = newton_raphson(
            NewtonOptions {
                max_iterations: 5,
                max_step: 5.0,
                max_half_steps: 5,
                gradient_tolerance: 1e-8,
                step_tolerance: 1e-3,
                decrement_tolerance: 0.0,
            },
            vec![0.0],
            |beta| {
                Ok(IterationQuantities {
                    log_likelihood: if beta[0] == 0.0 { -1e6 } else { -1e6 - 1e-9 },
                    modified_score: vec![1e-6 - beta[0]],
                    step_matrix: Mat::identity(1, 1),
                    information: None,
                    gram_diagonal: None,
                })
            },
        )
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
            let result = newton_raphson(
                NewtonOptions {
                    max_iterations: 5,
                    max_step: 5.0,
                    max_half_steps: 5,
                    gradient_tolerance: 1e-8,
                    step_tolerance: 1e-3,
                    decrement_tolerance: 0.0,
                },
                vec![0.0],
                |beta| {
                    evals += 1;
                    Ok(IterationQuantities {
                        log_likelihood: if beta[0] == 0.0 { -1e6 } else { -1e6 - loss },
                        modified_score: vec![1.5e-5 - beta[0]],
                        step_matrix: Mat::identity(1, 1),
                        information: None,
                        gram_diagonal: None,
                    })
                },
            )
            .unwrap();
            assert_eq!(result.status, expected_status);
            assert_eq!(result.beta, vec![expected_beta]);
            assert_eq!(evals, expected_evals);
        }

        // If predicted_gain itself exceeds rounding error (here 0.5 * 1e-4^2 * 1e4 = 5e-5 >> 1.78e-9),
        // even a 1e-9 dip is not excused as rounding noise.
        let large_gain = newton_raphson(
            NewtonOptions {
                max_iterations: 5,
                max_step: 5.0,
                max_half_steps: 2,
                gradient_tolerance: 1e-8,
                step_tolerance: 1e-3,
                decrement_tolerance: 0.0,
            },
            vec![0.0],
            |beta| {
                Ok(IterationQuantities {
                    log_likelihood: if beta[0] == 0.0 { -1e6 } else { -1e6 - 1e-9 },
                    modified_score: vec![1.0 - 1e4 * beta[0]],
                    step_matrix: mat![[1e4]],
                    information: None,
                    gram_diagonal: None,
                })
            },
        )
        .unwrap();
        assert_eq!(large_gain.status, FitStatus::StepHalvingFailed);
        assert_eq!(large_gain.beta, vec![0.0]);

        // A non-ascent step (predicted_gain <= 0) is never excused as rounding noise.
        let descent = newton_raphson(
            NewtonOptions {
                max_iterations: 5,
                max_step: 5.0,
                max_half_steps: 2,
                gradient_tolerance: 1e-8,
                step_tolerance: 1e-3,
                decrement_tolerance: 0.0,
            },
            vec![0.0],
            |beta| {
                Ok(IterationQuantities {
                    log_likelihood: if beta[0] == 0.0 { -1e6 } else { -1e6 - 1e-10 },
                    modified_score: vec![1e-5],
                    step_matrix: mat![[-1.0]],
                    information: None,
                    gram_diagonal: None,
                })
            },
        )
        .unwrap();
        assert_eq!(descent.status, FitStatus::StepHalvingFailed);
        assert_eq!(descent.beta, vec![0.0]);
    }

    #[test]
    fn singular_step_matrix_falls_back_to_least_squares_step() {
        let result = newton_raphson(
            NewtonOptions {
                max_iterations: 1,
                max_step: 5.0,
                max_half_steps: 0,
                gradient_tolerance: 0.0,
                step_tolerance: 0.0,
                decrement_tolerance: 0.0,
            },
            vec![0.0; 2],
            |_| {
                Ok(IterationQuantities {
                    log_likelihood: 0.0,
                    modified_score: vec![1.0, 1.0],
                    step_matrix: mat![[1.0, 1.0], [1.0, 1.0]],
                    information: None,
                    gram_diagonal: None,
                })
            },
        )
        .unwrap();

        assert_eq!(result.status, FitStatus::MaximumIterations);
        for beta in result.beta {
            assert!((beta - 0.5).abs() < 1e-12);
        }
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
            let result = newton_raphson(
                NewtonOptions {
                    max_iterations: 5,
                    max_step: 5.0,
                    max_half_steps,
                    gradient_tolerance: 1e-8,
                    step_tolerance: 1e-8,
                    decrement_tolerance: 0.0,
                },
                vec![0.0],
                |beta| {
                    if beta[0] > 1.5 {
                        return Err(Error::RankDeficient {
                            rank: 0,
                            required: 1,
                        });
                    }
                    Ok(IterationQuantities {
                        log_likelihood: -(beta[0] - 1.0).powi(2),
                        modified_score: vec![2.0 * (1.0 - beta[0])],
                        step_matrix: Mat::identity(1, 1),
                        information: None,
                        gram_diagonal: None,
                    })
                },
            )
            .unwrap();
            assert_eq!(result.status, expected_status);
            assert_eq!(result.beta, vec![expected_beta]);
        }
    }

    #[test]
    fn step_halving_failure_returns_last_accepted_state() {
        let result = newton_raphson(
            NewtonOptions {
                max_iterations: 1,
                max_step: 5.0,
                max_half_steps: 2,
                gradient_tolerance: 0.0,
                step_tolerance: 0.0,
                decrement_tolerance: 0.0,
            },
            vec![0.0],
            |beta| {
                Ok(IterationQuantities {
                    log_likelihood: if beta[0] == 0.0 { 0.0 } else { -1.0 },
                    modified_score: vec![1.0],
                    step_matrix: Mat::identity(1, 1),
                    information: None,
                    gram_diagonal: None,
                })
            },
        )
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
        let result = newton_raphson(
            NewtonOptions {
                max_iterations: 5,
                max_step: 5.0,
                max_half_steps: 5,
                gradient_tolerance: 1e-8,
                step_tolerance: 1e-4,
                decrement_tolerance: 1e-3,
            },
            vec![0.0],
            |_| {
                evals += 1;
                Ok(IterationQuantities {
                    log_likelihood: -1e5,
                    modified_score: vec![0.5],
                    step_matrix: mat![[1e6]],
                    information: None,
                    gram_diagonal: None,
                })
            },
        )
        .unwrap();
        assert_eq!(result.status, FitStatus::Converged);
        assert_eq!(result.iterations, 0);
        assert_eq!(evals, 1);
    }

    #[test]
    fn decrement_tolerance_requires_step_below_xtol() {
        // Models unpenalized separation: score = 1e-8 and I = 1e-8 give a tiny decrement
        // (1e-4 < 1e-3), but delta = 1.0 exceeds xtol = 1e-4, so the solver must not converge.
        let result = newton_raphson(
            NewtonOptions {
                max_iterations: 1,
                max_step: 5.0,
                max_half_steps: 0,
                gradient_tolerance: 0.0,
                step_tolerance: 1e-4,
                decrement_tolerance: 1e-3,
            },
            vec![0.0],
            |_| {
                Ok(IterationQuantities {
                    log_likelihood: 0.0,
                    modified_score: vec![1e-8],
                    step_matrix: mat![[1e-8]],
                    information: None,
                    gram_diagonal: None,
                })
            },
        )
        .unwrap();
        assert_eq!(result.status, FitStatus::MaximumIterations);
    }

    #[test]
    fn decrement_tolerance_uses_information_not_step_matrix() {
        // step_matrix = 100, information = 1, score = 5e-4:
        // delta = 5e-6 < xtol = 1e-4, and step-matrix decrement = 5e-5 < 1e-4,
        // but true Fisher decrement = 5e-4 > 1e-4.
        let run = |decrement_tolerance| {
            newton_raphson(
                NewtonOptions {
                    max_iterations: 1,
                    max_step: 5.0,
                    max_half_steps: 0,
                    gradient_tolerance: 0.0,
                    step_tolerance: 1e-4,
                    decrement_tolerance,
                },
                vec![0.0],
                |_| {
                    Ok(IterationQuantities {
                        log_likelihood: 0.0,
                        modified_score: vec![5e-4],
                        step_matrix: mat![[100.0]],
                        information: Some(mat![[1.0]]),
                        gram_diagonal: None,
                    })
                },
            )
            .unwrap()
        };
        assert_eq!(run(1e-4).status, FitStatus::MaximumIterations);
        assert_eq!(run(1e-3).status, FitStatus::Converged);
    }

    #[test]
    fn decrement_tolerance_ignores_singular_or_cancelled_information() {
        let base_options = NewtonOptions {
            max_iterations: 1,
            max_step: 5.0,
            max_half_steps: 0,
            gradient_tolerance: 0.0,
            step_tolerance: 1.0,
            decrement_tolerance: 1.0,
        };
        // Singular step matrix falls back to least squares, so decrement is unavailable.
        let singular_step = newton_raphson(base_options, vec![0.0; 2], |_| {
            Ok(IterationQuantities {
                log_likelihood: 0.0,
                modified_score: vec![1e-6, 1e-6],
                step_matrix: mat![[1.0, 1.0], [1.0, 1.0]],
                information: None,
                gram_diagonal: None,
            })
        })
        .unwrap();
        assert_eq!(singular_step.status, FitStatus::MaximumIterations);

        // Singular Fisher information with SPD step matrix must not converge via decrement.
        let singular_info = newton_raphson(base_options, vec![0.0; 2], |_| {
            Ok(IterationQuantities {
                log_likelihood: 0.0,
                modified_score: vec![1e-6, 1e-6],
                step_matrix: mat![[2.0, 1.0], [1.0, 2.0]],
                information: Some(mat![[1.0, 1.0], [1.0, 1.0]]),
                gram_diagonal: None,
            })
        })
        .unwrap();
        assert_eq!(singular_info.status, FitStatus::MaximumIterations);

        // Cancelled information matrix must not converge via decrement.
        let cancelled = newton_raphson(base_options, vec![0.0], |_| {
            Ok(IterationQuantities {
                log_likelihood: 0.0,
                modified_score: vec![1e-12],
                step_matrix: mat![[1e-17]],
                information: None,
                gram_diagonal: Some(vec![1.0]),
            })
        })
        .unwrap();
        assert_eq!(cancelled.status, FitStatus::MaximumIterations);
    }
}
