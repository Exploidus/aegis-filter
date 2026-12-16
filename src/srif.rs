//! Square Root Covariance Filter (Potter / Householder QR formulation) for numerically
//! ill-conditioned systems and single-precision (`f32`) embedded targets.
//!
//! Maintains the square-root factor `S` such that `P = S * S^T`, guaranteeing positive
//! semi-definiteness without squaring condition numbers or subtracting covariance matrices.

use crate::common::{FilterError, FloatOps, Real};

/// Square-Root Covariance Kalman Filter (`N`-state, `M`-measurement, `#![no_std]` static allocation).
#[derive(Debug, Clone)]
pub struct SquareRootKalmanFilter<const N: usize, const M: usize> {
    state: [Real; N],
    /// Square-root factor `S` where `P = S * S^T`.
    sqrt_cov: [[Real; N]; N],
    /// State transition matrix `F` (`N x N`).
    f_mat: [[Real; N]; N],
    /// Square-root of process noise `Q_sqrt` (`N x N`, where `Q = Q_sqrt * Q_sqrt^T`).
    q_sqrt: [[Real; N]; N],
    /// Observation matrix `H` (`M x N`).
    h_mat: [[Real; N]; M],
    /// Diagonal measurement noise variances `R_diag` (`M`).
    r_diag: [Real; M],
    gate_sigma: Option<Real>,
}

impl<const N: usize, const M: usize> SquareRootKalmanFilter<N, M> {
    /// Creates a new Square-Root Covariance Filter from initial state, Cholesky/square-root
    /// factor `s0` (`P0 = s0 * s0^T`), transition `f_mat`, process noise factor `q_sqrt`,
    /// observation matrix `h_mat`, and diagonal measurement variances `r_diag`.
    pub fn new(
        initial_state: [Real; N],
        s0: [[Real; N]; N],
        f_mat: [[Real; N]; N],
        q_sqrt: [[Real; N]; N],
        h_mat: [[Real; N]; M],
        r_diag: [Real; M],
        gate_sigma: Option<Real>,
    ) -> Result<Self, FilterError> {
        for &v in &initial_state {
            if !v.is_finite() {
                return Err(FilterError::NonFiniteInput);
            }
        }
        for row in &s0 {
            for &v in row {
                if !v.is_finite() {
                    return Err(FilterError::NonFiniteInput);
                }
            }
        }
        for &r in &r_diag {
            if !r.is_finite() || r <= 0.0 {
                return Err(FilterError::InvalidParameter);
            }
        }
        if let Some(g) = gate_sigma {
            if !g.is_finite() || g <= 0.0 {
                return Err(FilterError::InvalidParameter);
            }
        }
        Ok(Self {
            state: initial_state,
            sqrt_cov: s0,
            f_mat,
            q_sqrt,
            h_mat,
            r_diag,
            gate_sigma,
        })
    }

    pub fn state(&self) -> &[Real; N] {
        &self.state
    }

    pub fn sqrt_covariance(&self) -> &[[Real; N]; N] {
        &self.sqrt_cov
    }

    /// Reconstructs full covariance `P = S * S^T` (guaranteed symmetric PSD).
    #[allow(clippy::needless_range_loop)]
    pub fn covariance(&self) -> [[Real; N]; N] {
        let mut p = [[0.0 as Real; N]; N];
        for i in 0..N {
            for j in i..N {
                let mut sum = 0.0 as Real;
                for k in 0..N {
                    sum += self.sqrt_cov[i][k] * self.sqrt_cov[j][k];
                }
                p[i][j] = sum;
                p[j][i] = sum;
            }
        }
        p
    }

    /// Time update: propagates `x = F * x` and triangularizes `[F * S, Q_sqrt]`
    /// via Modified Gram-Schmidt / Householder orthonormalization on rows so `S_new * S_new^T = F*P*F^T + Q`.
    #[allow(clippy::needless_range_loop)]
    pub fn predict(&mut self) -> Result<(), FilterError> {
        let mut next_x = [0.0 as Real; N];
        for i in 0..N {
            let mut sum = 0.0 as Real;
            for j in 0..N {
                sum += self.f_mat[i][j] * self.state[j];
            }
            if !sum.is_finite() {
                return Err(FilterError::NumericalInstability);
            }
            next_x[i] = sum;
        }
        self.state = next_x;

        // Form A_rows[i] = [ (F*S)[i, 0..N], Q_sqrt[i, 0..N] ] (each row has 2*N columns).
        // We compute lower-triangular S_new such that S_new * S_new^T = A * A^T
        // via Cholesky-free row Gram-Schmidt on the 2N-dimensional row vectors.
        // Note: orthonormalizing rows of A gives L = S_new directly without squaring!
        let mut fs = [[0.0 as Real; N]; N];
        for i in 0..N {
            for j in 0..N {
                let mut sum = 0.0 as Real;
                for k in 0..N {
                    sum += self.f_mat[i][k] * self.sqrt_cov[k][j];
                }
                fs[i][j] = sum;
            }
        }

        // Row-wise Modified Gram-Schmidt in R^(2N):
        // v_i = [fs[i], q_sqrt[i]], project onto orthonormal basis q_0..q_{i-1}.
        let mut basis_a = [[0.0 as Real; N]; N];
        let mut basis_b = [[0.0 as Real; N]; N];
        let mut s_new = [[0.0 as Real; N]; N];

        for i in 0..N {
            let mut va = fs[i];
            let mut vb = self.q_sqrt[i];

            for j in 0..i {
                let mut dot = 0.0 as Real;
                for k in 0..N {
                    dot += va[k] * basis_a[j][k] + vb[k] * basis_b[j][k];
                }
                s_new[i][j] = dot;
                for k in 0..N {
                    va[k] -= dot * basis_a[j][k];
                    vb[k] -= dot * basis_b[j][k];
                }
            }

            let mut norm_sq = 0.0 as Real;
            for k in 0..N {
                norm_sq += va[k] * va[k] + vb[k] * vb[k];
            }
            if !norm_sq.is_finite() {
                return Err(FilterError::NumericalInstability);
            }
            let norm = norm_sq.sqrt_val();
            s_new[i][i] = norm;
            if norm > (1e-12 as Real) {
                let inv = 1.0 / norm;
                for k in 0..N {
                    basis_a[i][k] = va[k] * inv;
                    basis_b[i][k] = vb[k] * inv;
                }
            }
        }

        self.sqrt_cov = s_new;
        Ok(())
    }

    /// Sequential Potter square-root measurement update for all `M` scalar measurements.
    #[allow(clippy::needless_range_loop)]
    pub fn update(&mut self, z: &[Real; M]) -> Result<&[Real; N], FilterError> {
        for &val in z {
            if !val.is_finite() {
                return Err(FilterError::NonFiniteInput);
            }
        }

        for m in 0..M {
            let r = self.r_diag[m];
            // f = S^T * h_m
            let mut f = [0.0 as Real; N];
            let mut f_norm_sq = 0.0 as Real;
            let mut y_pred = 0.0 as Real;
            for i in 0..N {
                y_pred += self.h_mat[m][i] * self.state[i];
                let mut sum = 0.0 as Real;
                for row in 0..N {
                    sum += self.sqrt_cov[row][i] * self.h_mat[m][row];
                }
                f[i] = sum;
                f_norm_sq += sum * sum;
            }

            let innov = z[m] - y_pred;
            let alpha = f_norm_sq + r;
            if !alpha.is_finite() || alpha <= 0.0 {
                return Err(FilterError::SingularInnovation);
            }

            if let Some(gate) = self.gate_sigma {
                let nis = (innov * innov) / alpha;
                if nis > gate * gate {
                    return Err(FilterError::MeasurementGated);
                }
            }

            // Potter factor: gamma = 1 / (alpha + sqrt(alpha * r))
            let sqrt_ar = (alpha * r).sqrt_val();
            let gamma = 1.0 / (alpha + sqrt_ar);

            // sf = S * f
            let mut sf = [0.0 as Real; N];
            for i in 0..N {
                let mut sum = 0.0 as Real;
                for j in 0..N {
                    sum += self.sqrt_cov[i][j] * f[j];
                }
                sf[i] = sum;
            }

            // State update: x += (sf / alpha) * innov
            let inv_alpha = 1.0 / alpha;
            for i in 0..N {
                self.state[i] += sf[i] * inv_alpha * innov;
            }

            // Square-root update: S -= gamma * sf * f^T
            for i in 0..N {
                let g_sfi = gamma * sf[i];
                for j in 0..N {
                    self.sqrt_cov[i][j] -= g_sfi * f[j];
                }
            }
        }

        Ok(&self.state)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::linear::LinearKalmanFilter;

    #[test]
    fn srif_matches_linear_kalman_on_2d_tracking() {
        let dt = 0.1;
        let f = [[1.0, dt], [0.0, 1.0]];
        let q_std = 0.05;
        let q_sqrt = [[q_std, 0.0], [0.0, q_std]];
        let q_cov = [[q_std * q_std, 0.0], [0.0, q_std * q_std]];
        let h_srif = [[1.0, 0.0]]; // M x N = 1 x 2
        let h_lin = [[1.0, 0.0]]; // M x N = 1 x 2
        let r = 0.25;
        let s0 = [[1.0, 0.0], [0.0, 1.0]];

        let mut srif =
            SquareRootKalmanFilter::new([0.0, 1.0], s0, f, q_sqrt, h_srif, [r], None).unwrap();
        let mut lkf = LinearKalmanFilter::new([0.0, 1.0], s0, f, q_cov, h_lin, [[r]]).unwrap();

        for step in 1..=10 {
            srif.predict().unwrap();
            lkf.predict().unwrap();
            let z = step as Real * dt * 1.02;
            srif.update(&[z]).unwrap();
            lkf.update(&[z], None).unwrap();
        }

        let p_srif = srif.covariance();
        let p_lkf = lkf.p;
        for i in 0..2 {
            assert!((srif.state()[i] - lkf.x[i]).abs() < 1e-4);
            for j in 0..2 {
                assert!((p_srif[i][j] - p_lkf[i][j]).abs() < 1e-4);
            }
        }
    }

    #[test]
    fn srif_preserves_psd_under_ill_conditioned_measurements() {
        let s0 = [[1e3, 0.0], [0.0, 1e-3]];
        let f = [[1.0, 0.01], [0.0, 1.0]];
        let q_sqrt = [[1e-5, 0.0], [0.0, 1e-5]];
        let h = [[1.0, 0.0]];
        let mut srif =
            SquareRootKalmanFilter::new([0.0, 0.0], s0, f, q_sqrt, h, [1e-6], None).unwrap();

        for _ in 0..20 {
            srif.predict().unwrap();
            srif.update(&[0.5]).unwrap();
        }
        let p = srif.covariance();
        assert!(p[0][0] > 0.0 && p[1][1] > 0.0);
        let det = p[0][0] * p[1][1] - p[0][1] * p[1][0];
        assert!(det >= 0.0, "determinant must remain non-negative: {det}");
    }
}
