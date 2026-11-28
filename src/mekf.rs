//! Multiplicative Extended Kalman Filter (MEKF) for high-agility 3D attitude estimation.
//!
//! Uses a unit quaternion for the nominal attitude and a minimal 3-parameter Gibbs vector
//! (`g = tan(dtheta / 2) * u`) for the attitude error state, eliminating gimbal lock while
//! enforcing strict unit quaternion normalization invariants (`||q|| = 1 +/- 1e-6`).
#![allow(clippy::needless_range_loop)]

use crate::common::{FilterError, FloatOps, Real, DEFAULT_OUTLIER_GATE_SIGMA};
use crate::eskf::{Quaternion, Vector3};
use crate::linear::{check_matrix_conditioning, invert_matrix};
use crate::simd::{joseph_form_covariance_update, propagate_covariance};

/// Strict unit quaternion normalization invariant tolerance (`||q|| = 1 +/- 1e-6`).
pub const QUATERNION_NORM_TOLERANCE: Real = 1e-6;

/// Maximum allowable pre-normalization drift before failing closed as numerical divergence.
pub const QUATERNION_DIVERGENCE_LIMIT: Real = 1e-2;

/// 3-parameter Gibbs vector attitude error representation (`g = delta_q_vec / delta_q_w`).
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct GibbsVector {
    pub x: Real,
    pub y: Real,
    pub z: Real,
}

impl GibbsVector {
    pub const ZERO: Self = Self {
        x: 0.0,
        y: 0.0,
        z: 0.0,
    };

    #[inline(always)]
    pub const fn new(x: Real, y: Real, z: Real) -> Self {
        Self { x, y, z }
    }

    #[inline(always)]
    pub fn is_valid(&self) -> bool {
        self.x.is_valid_float() && self.y.is_valid_float() && self.z.is_valid_float()
    }

    /// Maps the 3-parameter Gibbs vector to an exact unit quaternion:
    /// `delta_q = [1, gx, gy, gz] / sqrt(1 + ||g||^2)`.
    #[inline]
    pub fn to_unit_quaternion(&self) -> Result<Quaternion, FilterError> {
        if !self.is_valid() {
            return Err(FilterError::NonFiniteInput);
        }
        let norm_sq = 1.0 + self.x * self.x + self.y * self.y + self.z * self.z;
        if !norm_sq.is_valid_float() || norm_sq <= 0.0 {
            return Err(FilterError::NumericalInstability);
        }
        let inv = 1.0 / norm_sq.sqrt_val();
        Ok(Quaternion::new(
            inv,
            self.x * inv,
            self.y * inv,
            self.z * inv,
        ))
    }

    /// Extracts the shortest-arc Gibbs vector from an error quaternion.
    #[inline]
    pub fn from_error_quaternion(q: &Quaternion) -> Result<Self, FilterError> {
        if !q.is_valid() {
            return Err(FilterError::NonFiniteInput);
        }
        let sign = if q.w < 0.0 { -1.0 } else { 1.0 };
        let w = q.w * sign;
        if w < 1e-6 {
            return Err(FilterError::NumericalInstability);
        }
        let inv_w = 1.0 / w;
        Ok(Self::new(
            q.x * sign * inv_w,
            q.y * sign * inv_w,
            q.z * sign * inv_w,
        ))
    }
}

/// Exact trigonometric exponential map from rotation vector `theta_vec = omega * dt`
/// to a unit quaternion, accurate for high angular velocities without Taylor truncation drift.
#[inline]
pub fn quaternion_from_rotation_vector_exact(v: &Vector3) -> Result<Quaternion, FilterError> {
    if !v.is_valid() {
        return Err(FilterError::NonFiniteInput);
    }
    let theta_sq = v.norm_squared();
    if theta_sq < 1e-16 {
        return Quaternion::new(1.0, 0.5 * v.x, 0.5 * v.y, 0.5 * v.z).normalized();
    }
    let theta = theta_sq.sqrt_val();
    let (sin_half, cos_half) = (0.5 * theta).sin_cos_val();
    let factor = sin_half / theta;
    Ok(Quaternion::new(
        cos_half,
        v.x * factor,
        v.y * factor,
        v.z * factor,
    ))
}

/// Spectral noise densities for the 6-state MEKF (`[delta_theta, delta_gyro_bias]`).
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct MekfNoiseParameters {
    pub gyro_noise_density: Real,
    pub gyro_bias_random_walk: Real,
}

impl MekfNoiseParameters {
    pub fn new(gyro_noise_density: Real, gyro_bias_random_walk: Real) -> Result<Self, FilterError> {
        if !gyro_noise_density.is_valid_float()
            || !gyro_bias_random_walk.is_valid_float()
            || gyro_noise_density < 0.0
            || gyro_bias_random_walk < 0.0
        {
            return Err(FilterError::InvalidParameter);
        }
        Ok(Self {
            gyro_noise_density,
            gyro_bias_random_walk,
        })
    }
}

/// Multiplicative Extended Kalman Filter (MEKF) for 3D attitude and gyroscope bias estimation.
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct MultiplicativeExtendedKalmanFilter {
    pub attitude: Quaternion,
    pub gyro_bias: Vector3,
    pub covariance: [[Real; 6]; 6],
    pub noise: MekfNoiseParameters,
    pub renormalize_interval: usize,
    pub step_count: usize,
}

impl MultiplicativeExtendedKalmanFilter {
    /// Initializes the MEKF, validating covariance conditioning and unit quaternion norm.
    pub fn new(
        initial_attitude: Quaternion,
        initial_bias: Vector3,
        initial_covariance: [[Real; 6]; 6],
        noise: MekfNoiseParameters,
        renormalize_interval: usize,
    ) -> Result<Self, FilterError> {
        if !initial_attitude.is_valid() || !initial_bias.is_valid() {
            return Err(FilterError::NonFiniteInput);
        }
        if renormalize_interval == 0 {
            return Err(FilterError::InvalidParameter);
        }
        check_matrix_conditioning(&initial_covariance, crate::DEFAULT_MAX_CONDITION_NUMBER)?;

        let mut mekf = Self {
            attitude: initial_attitude,
            gyro_bias: initial_bias,
            covariance: initial_covariance,
            noise,
            renormalize_interval,
            step_count: 0,
        };
        mekf.enforce_unit_norm()?;
        Ok(mekf)
    }

    /// Checks `||q|| = 1 +/- 1e-6` without mutating state.
    pub fn verify_norm_invariant(&self) -> Result<Real, FilterError> {
        if !self.attitude.is_valid() {
            return Err(FilterError::NonFiniteInput);
        }
        let norm = self.attitude.norm();
        let drift = (norm - 1.0).abs_val();
        if drift > QUATERNION_NORM_TOLERANCE {
            return Err(FilterError::NumericalInstability);
        }
        Ok(norm)
    }

    /// Enforces unit quaternion normalization, failing closed if drift exceeds `QUATERNION_DIVERGENCE_LIMIT`.
    pub fn enforce_unit_norm(&mut self) -> Result<(), FilterError> {
        if !self.attitude.is_valid() {
            return Err(FilterError::NonFiniteInput);
        }
        let norm = self.attitude.norm();
        let drift = (norm - 1.0).abs_val();
        if !drift.is_valid_float() || drift > QUATERNION_DIVERGENCE_LIMIT {
            return Err(FilterError::NumericalInstability);
        }
        self.attitude = self.attitude.normalized()?;
        self.verify_norm_invariant()?;
        Ok(())
    }

    /// Propagates nominal attitude and 6x6 error covariance using unbiased gyroscope rate.
    pub fn predict(&mut self, gyro: &Vector3, dt: Real) -> Result<(), FilterError> {
        if !gyro.is_valid() || !dt.is_valid_float() {
            return Err(FilterError::NonFiniteInput);
        }
        if dt <= 0.0 {
            return Err(FilterError::InvalidParameter);
        }

        let omega = gyro.sub(&self.gyro_bias);
        let dtheta = omega.scale(dt);
        let dq = quaternion_from_rotation_vector_exact(&dtheta)?;

        self.attitude = self.attitude.multiply(&dq);
        self.step_count += 1;

        let drift = (self.attitude.norm() - 1.0).abs_val();
        if !drift.is_valid_float() || drift > QUATERNION_DIVERGENCE_LIMIT {
            return Err(FilterError::NumericalInstability);
        }
        if self.step_count.is_multiple_of(self.renormalize_interval)
            || drift > QUATERNION_NORM_TOLERANCE * 0.5
        {
            self.enforce_unit_norm()?;
        } else {
            self.verify_norm_invariant()?;
        }

        // State transition F (6x6):
        // [ I - [omega*dt]_x , -I * dt ]
        // [        0         ,    I    ]
        let mut f = [[0.0; 6]; 6];
        for i in 0..6 {
            f[i][i] = 1.0;
        }
        f[0][1] = dtheta.z;
        f[0][2] = -dtheta.y;
        f[1][0] = -dtheta.z;
        f[1][2] = dtheta.x;
        f[2][0] = dtheta.y;
        f[2][1] = -dtheta.x;

        f[0][3] = -dt;
        f[1][4] = -dt;
        f[2][5] = -dt;

        let q_theta = self.noise.gyro_noise_density * self.noise.gyro_noise_density * dt;
        let q_bias = self.noise.gyro_bias_random_walk * self.noise.gyro_bias_random_walk * dt;
        let qd = [q_theta, q_theta, q_theta, q_bias, q_bias, q_bias];

        let mut next_cov = [[0.0; 6]; 6];
        propagate_covariance(&f, &self.covariance, &qd, &mut next_cov);
        self.covariance = next_cov;
        Ok(())
    }

    /// Updates attitude and gyro bias from a 3D body-frame vector observation (e.g. star tracker / sun sensor).
    pub fn update_vector(
        &mut self,
        body_meas: &Vector3,
        inertial_ref: &Vector3,
        meas_cov: [[Real; 3]; 3],
        gate_sigma: Option<Real>,
    ) -> Result<(), FilterError> {
        if !body_meas.is_valid() || !inertial_ref.is_valid() {
            return Err(FilterError::NonFiniteInput);
        }
        check_matrix_conditioning(&meas_cov, crate::DEFAULT_MAX_CONDITION_NUMBER)?;

        let pred_body = self.attitude.unrotate_vector(inertial_ref);
        let y = [
            body_meas.x - pred_body.x,
            body_meas.y - pred_body.y,
            body_meas.z - pred_body.z,
        ];

        // H = [ [pred_body]_x | 0_3x3 ]
        let mut h = [[0.0; 6]; 3];
        h[0][1] = -pred_body.z;
        h[0][2] = pred_body.y;
        h[1][0] = pred_body.z;
        h[1][2] = -pred_body.x;
        h[2][0] = -pred_body.y;
        h[2][1] = pred_body.x;

        self.apply_3d_measurement_update(&y, &h, &meas_cov, gate_sigma)
    }

    /// Updates attitude and gyro bias from a direct attitude quaternion measurement.
    pub fn update_quaternion(
        &mut self,
        q_meas: &Quaternion,
        meas_cov: [[Real; 3]; 3],
        gate_sigma: Option<Real>,
    ) -> Result<(), FilterError> {
        if !q_meas.is_valid() {
            return Err(FilterError::NonFiniteInput);
        }
        let drift = (q_meas.norm() - 1.0).abs_val();
        if !drift.is_valid_float() || drift > QUATERNION_DIVERGENCE_LIMIT {
            return Err(FilterError::NumericalInstability);
        }
        let qm = q_meas.normalized()?;
        check_matrix_conditioning(&meas_cov, crate::DEFAULT_MAX_CONDITION_NUMBER)?;

        let q_err = self.attitude.conjugate().multiply(&qm);
        let gibbs = GibbsVector::from_error_quaternion(&q_err)?;
        let y = [2.0 * gibbs.x, 2.0 * gibbs.y, 2.0 * gibbs.z];

        // H = [ I_3 | 0_3x3 ]
        let mut h = [[0.0; 6]; 3];
        h[0][0] = 1.0;
        h[1][1] = 1.0;
        h[2][2] = 1.0;

        self.apply_3d_measurement_update(&y, &h, &meas_cov, gate_sigma)
    }

    fn apply_3d_measurement_update(
        &mut self,
        y: &[Real; 3],
        h: &[[Real; 6]; 3],
        r: &[[Real; 3]; 3],
        gate_sigma: Option<Real>,
    ) -> Result<(), FilterError> {
        let mut pht = [[0.0; 3]; 6];
        for i in 0..6 {
            for j in 0..3 {
                let mut sum = 0.0;
                for k in 0..6 {
                    sum += self.covariance[i][k] * h[j][k];
                }
                pht[i][j] = sum;
            }
        }

        let mut s = [[0.0; 3]; 3];
        for i in 0..3 {
            for j in 0..3 {
                let mut sum = r[i][j];
                for k in 0..6 {
                    sum += h[i][k] * pht[k][j];
                }
                s[i][j] = sum;
            }
        }

        let s_inv = invert_matrix(&s)?;

        let gate = gate_sigma.unwrap_or(DEFAULT_OUTLIER_GATE_SIGMA);
        if gate <= 0.0 || !gate.is_valid_float() {
            return Err(FilterError::InvalidParameter);
        }
        let mut d2 = 0.0;
        for i in 0..3 {
            for j in 0..3 {
                d2 += y[i] * s_inv[i][j] * y[j];
            }
        }
        if !d2.is_valid_float() || d2 < 0.0 {
            return Err(FilterError::NumericalInstability);
        }
        if d2 > gate * gate {
            return Err(FilterError::MeasurementGated);
        }

        let mut k_gain = [[0.0; 3]; 6];
        for i in 0..6 {
            for j in 0..3 {
                let mut sum = 0.0;
                for l in 0..3 {
                    sum += pht[i][l] * s_inv[l][j];
                }
                k_gain[i][j] = sum;
            }
        }

        let mut dx = [0.0; 6];
        for i in 0..6 {
            dx[i] = k_gain[i][0] * y[0] + k_gain[i][1] * y[1] + k_gain[i][2] * y[2];
            if !dx[i].is_valid_float() {
                return Err(FilterError::NumericalInstability);
            }
        }

        let mut e = [[0.0; 6]; 6];
        for i in 0..6 {
            for j in 0..6 {
                let mut kh = 0.0;
                for l in 0..3 {
                    kh += k_gain[i][l] * h[l][j];
                }
                e[i][j] = if i == j { 1.0 - kh } else { -kh };
            }
        }
        let mut next_cov = [[0.0; 6]; 6];
        joseph_form_covariance_update(&e, &self.covariance, &k_gain, r, &mut next_cov);
        self.covariance = next_cov;

        // Multiplicative attitude reset using 3-parameter Gibbs vector (g = delta_theta / 2)
        let gibbs = GibbsVector::new(0.5 * dx[0], 0.5 * dx[1], 0.5 * dx[2]);
        let dq = gibbs.to_unit_quaternion()?;
        self.attitude = self.attitude.multiply(&dq);
        self.enforce_unit_norm()?;

        self.gyro_bias.x += dx[3];
        self.gyro_bias.y += dx[4];
        self.gyro_bias.z += dx[5];
        if !self.gyro_bias.is_valid() {
            return Err(FilterError::NumericalInstability);
        }

        Ok(())
    }
}
