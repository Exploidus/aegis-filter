//! Kani / CBMC formal verification harnesses for `aegis-filter`.
//!
//! Run with:
//! ```bash
//! cargo kani --harness verify_scalar_kalman_predict_preserves_psd
//! cargo kani --harness verify_scalar_kalman_update_preserves_psd_and_no_div_zero
//! cargo kani --harness verify_linear_kalman_2x2_predict_update_psd
//! cargo kani --harness verify_invert_matrix_2x2_no_div_zero
//! ```

use crate::{invert_matrix, LinearKalmanFilter, Real, ScalarKalmanFilter};

fn bounded_real(min: Real, max: Real) -> Real {
    let v: Real = kani::any();
    kani::assume(v.is_finite() && v >= min && v <= max);
    v
}

#[kani::proof]
fn verify_scalar_kalman_predict_preserves_psd() {
    let x0 = bounded_real(-1.0e4, 1.0e4);
    let p0 = bounded_real(1.0e-6, 1.0e4);
    let q = bounded_real(0.0, 1.0e3);
    let r = bounded_real(1.0e-6, 1.0e4);
    let u = bounded_real(-1.0e3, 1.0e3);

    let mut kf = ScalarKalmanFilter::new(x0, p0, q, r).expect("valid bounded params");
    let res = kf.predict(u);
    assert!(res.is_ok());
    assert!(kf.state().is_finite());
    assert!(kf.variance().is_finite() && kf.variance() > 0.0);
}

#[kani::proof]
fn verify_scalar_kalman_update_preserves_psd_and_no_div_zero() {
    let x0 = bounded_real(-1.0e3, 1.0e3);
    let p0 = bounded_real(1.0e-6, 1.0e3);
    let q = bounded_real(0.0, 1.0e2);
    let r = bounded_real(1.0e-6, 1.0e3);
    let z = bounded_real(-1.0e3, 1.0e3);
    let use_gate: bool = kani::any();
    let gate = if use_gate {
        Some(bounded_real(0.5, 10.0))
    } else {
        None
    };

    let mut kf = ScalarKalmanFilter::new(x0, p0, q, r).expect("valid bounded params");
    if let Ok(est) = kf.update(z, gate) {
        assert!(est.is_finite());
        assert!(kf.state().is_finite());
        assert!(kf.variance().is_finite() && kf.variance() > 0.0);
    }
}

#[kani::proof]
#[kani::unwind(4)]
fn verify_linear_kalman_2x2_predict_update_psd() {
    let p00 = bounded_real(1.0e-3, 1.0e2);
    let p11 = bounded_real(1.0e-3, 1.0e2);
    let q00 = bounded_real(0.0, 10.0);
    let q11 = bounded_real(0.0, 10.0);
    let r00 = bounded_real(1.0e-3, 1.0e2);
    let dt = bounded_real(0.001, 0.5);
    let z0 = bounded_real(-1.0e2, 1.0e2);

    let f = [[1.0, dt], [0.0, 1.0]];
    let p0 = [[p00, 0.0], [0.0, p11]];
    let q = [[q00, 0.0], [0.0, q11]];
    let h = [[1.0, 0.0]];
    let r = [[r00]];

    let mut kf =
        LinearKalmanFilter::<2, 1>::new([0.0, 0.0], p0, f, q, h, r).expect("valid 2x2 filter");

    if kf.predict().is_ok() {
        let p_pred = kf.p;
        assert!(p_pred[0][0].is_finite() && p_pred[0][0] >= 0.0);
        assert!(p_pred[1][1].is_finite() && p_pred[1][1] >= 0.0);
        let det_pred = p_pred[0][0] * p_pred[1][1] - p_pred[0][1] * p_pred[1][0];
        assert!(det_pred.is_finite() && det_pred >= -1.0e-9);

        if kf.update(&[z0], None).is_ok() {
            let p_upd = kf.p;
            assert!(p_upd[0][0].is_finite() && p_upd[0][0] >= 0.0);
            assert!(p_upd[1][1].is_finite() && p_upd[1][1] >= 0.0);
            let det_upd = p_upd[0][0] * p_upd[1][1] - p_upd[0][1] * p_upd[1][0];
            assert!(det_upd.is_finite() && det_upd >= -1.0e-9);
        }
    }
}

#[kani::proof]
#[kani::unwind(4)]
fn verify_invert_matrix_2x2_no_div_zero() {
    let a = bounded_real(-1.0e2, 1.0e2);
    let b = bounded_real(-1.0e2, 1.0e2);
    let c = bounded_real(-1.0e2, 1.0e2);
    let d = bounded_real(-1.0e2, 1.0e2);

    if let Ok(inv) = invert_matrix(&[[a, b], [c, d]]) {
        assert!(inv[0][0].is_finite());
        assert!(inv[0][1].is_finite());
        assert!(inv[1][0].is_finite());
        assert!(inv[1][1].is_finite());
    }
}
