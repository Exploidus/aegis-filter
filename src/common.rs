//! Core mathematical types, errors, and `#![no_std]` floating point helpers.

#[cfg(not(feature = "single-precision"))]
/// Type alias for floating-point precision used across aegis-filter (f64 default).
pub type Real = f64;

#[cfg(feature = "single-precision")]
/// Type alias for floating-point precision used across aegis-filter (f32 for single-precision FPUs).
pub type Real = f32;

/// Standard recommended 3-sigma innovation threshold for outlier and anomaly rejection.
pub const DEFAULT_OUTLIER_GATE_SIGMA: Real = 3.0;

#[cfg(not(feature = "single-precision"))]
/// Standard maximum condition number threshold for double-precision covariance matrices (10^12).
pub const DEFAULT_MAX_CONDITION_NUMBER: Real = 1e12;

#[cfg(feature = "single-precision")]
/// Standard maximum condition number threshold for single-precision covariance matrices (10^6).
pub const DEFAULT_MAX_CONDITION_NUMBER: Real = 1e6;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum FilterError {
    /// Provided float was NaN or infinite.
    NonFiniteInput,
    /// Provided covariance is non-positive definite or ill-conditioned.
    InvalidCovariance,
    /// Innovation covariance is singular or ill-conditioned for inversion.
    SingularInnovation,
    /// Measurement exceeded gating threshold and was rejected as an outlier.
    MeasurementGated,
    /// Internal matrix inversion failure or non-positive square root.
    NumericalInstability,
    /// Invalid parameter value provided (e.g., negative variance or zero threshold).
    InvalidParameter,
    /// Static capacity exceeded for fixed-size sensor buffers.
    CapacityExceeded,
}

impl core::fmt::Display for FilterError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::NonFiniteInput => write!(
                f,
                "Input contains non-finite floating point values (NaN or Inf)"
            ),
            Self::InvalidCovariance => write!(f, "Covariance is non-positive or ill-conditioned"),
            Self::SingularInnovation => {
                write!(f, "Innovation covariance is singular or ill-conditioned")
            }
            Self::MeasurementGated => write!(
                f,
                "Measurement was gated out as an outlier or adversarial spike"
            ),
            Self::NumericalInstability => write!(
                f,
                "Numerical instability occurred during matrix factorization or square root"
            ),
            Self::InvalidParameter => write!(f, "Invalid parameter value provided to filter"),
            Self::CapacityExceeded => write!(f, "Maximum registered sensor capacity exceeded"),
        }
    }
}

#[cfg(feature = "std")]
impl std::error::Error for FilterError {}

/// Trait providing safe, deterministic `#![no_std]` math operations for floating-point types.
pub trait FloatOps: Sized {
    fn is_valid_float(&self) -> bool;
    fn abs_val(self) -> Self;
    fn sqrt_val(self) -> Self;
    fn sin_cos_val(self) -> (Self, Self);
}

impl FloatOps for f64 {
    #[inline(always)]
    fn is_valid_float(&self) -> bool {
        self.is_finite()
    }

    #[inline(always)]
    fn abs_val(self) -> f64 {
        f64::from_bits(self.to_bits() & !(1u64 << 63))
    }

    #[inline]
    fn sqrt_val(self) -> f64 {
        #[cfg(feature = "std")]
        {
            self.sqrt()
        }
        #[cfg(not(feature = "std"))]
        {
            if self <= 0.0 {
                return 0.0;
            }
            if !self.is_finite() {
                return self;
            }
            // Fast IEEE-754 exponent halving initial guess: accurate to within ~2% across
            // the full dynamic range (1e-308 to 1e308), followed by quadratic Newton-Raphson.
            let init_bits = (self.to_bits() >> 1) + (1023u64 << 51);
            let mut curr = f64::from_bits(init_bits);
            for _ in 0..8 {
                let prev = curr;
                curr = 0.5 * (curr + self / curr);
                if (curr - prev).abs_val() <= 1e-15 * curr {
                    break;
                }
            }
            curr
        }
    }

    #[inline]
    fn sin_cos_val(self) -> (f64, f64) {
        #[cfg(feature = "std")]
        {
            self.sin_cos()
        }
        #[cfg(not(feature = "std"))]
        {
            // Range-reduce to [-pi, pi] and evaluate degree-9 minimax/Taylor series.
            const PI: f64 = core::f64::consts::PI;
            const TAU: f64 = core::f64::consts::TAU;
            let k = self / TAU;
            let k_round = if k >= 0.0 {
                (k + 0.5) as i64
            } else {
                (k - 0.5) as i64
            };
            let x = self - (k_round as f64) * TAU;
            let (x, sign_cos) = if x > PI * 0.5 {
                (PI - x, -1.0)
            } else if x < -PI * 0.5 {
                (-PI - x, -1.0)
            } else {
                (x, 1.0)
            };
            let x2 = x * x;
            let sin =
                x * (1.0 - x2 / 6.0 * (1.0 - x2 / 20.0 * (1.0 - x2 / 42.0 * (1.0 - x2 / 72.0))));
            let cos = sign_cos
                * (1.0 - x2 * 0.5 * (1.0 - x2 / 12.0 * (1.0 - x2 / 30.0 * (1.0 - x2 / 56.0))));
            (sin, cos)
        }
    }
}

impl FloatOps for f32 {
    #[inline(always)]
    fn is_valid_float(&self) -> bool {
        self.is_finite()
    }

    #[inline(always)]
    fn abs_val(self) -> f32 {
        f32::from_bits(self.to_bits() & !(1u32 << 31))
    }

    #[inline]
    fn sqrt_val(self) -> f32 {
        #[cfg(feature = "std")]
        {
            self.sqrt()
        }
        #[cfg(not(feature = "std"))]
        {
            if self <= 0.0 {
                return 0.0;
            }
            if !self.is_finite() {
                return self;
            }
            // Fast IEEE-754 single-precision exponent halving initial guess,
            // followed by quadratic Newton-Raphson iterations.
            let init_bits = (self.to_bits() >> 1) + (127u32 << 22);
            let mut curr = f32::from_bits(init_bits);
            for _ in 0..6 {
                let prev = curr;
                curr = 0.5 * (curr + self / curr);
                if (curr - prev).abs_val() <= 1e-6 * curr {
                    break;
                }
            }
            curr
        }
    }

    #[inline]
    fn sin_cos_val(self) -> (f32, f32) {
        let (s, c) = (self as f64).sin_cos_val();
        (s as f32, c as f32)
    }
}
