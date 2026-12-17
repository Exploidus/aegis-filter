use aegis_filter::{invert_matrix, LinearKalmanFilter, Real, ScalarKalmanFilter};

#[test]
fn contract_scalar_kalman_preserves_psd_across_grid() {
    let vals: [Real; 4] = [-100.0, -1.0, 0.5, 100.0];
    let pos_vals: [Real; 3] = [1e-4, 1.0, 100.0];

    for &x0 in &vals {
        for &p0 in &pos_vals {
            for &r in &pos_vals {
                let mut kf = ScalarKalmanFilter::new(x0, p0, 0.05, r).unwrap();
                kf.predict(0.25).unwrap();
                assert!(kf.state().is_finite());
                assert!(kf.variance() > 0.0);
                if let Ok(est) = kf.update(1.5, Some(5.0)) {
                    assert!(est.is_finite());
                    assert!(kf.variance() > 0.0);
                }
            }
        }
    }
}

#[test]
fn contract_linear_2x2_and_invert_matrix_psd_and_no_div_zero() {
    let f = [[1.0, 0.1], [0.0, 1.0]];
    let p0 = [[1.0, 0.0], [0.0, 1.0]];
    let q = [[0.01, 0.0], [0.0, 0.01]];
    let h = [[1.0, 0.0]];
    let r = [[0.25]];

    let mut kf = LinearKalmanFilter::<2, 1>::new([0.0, 0.0], p0, f, q, h, r).unwrap();
    for step in 0..20 {
        kf.predict().unwrap();
        kf.update(&[step as Real * 0.5], None).unwrap();
        let p = kf.p;
        assert!(p[0][0] >= 0.0 && p[1][1] >= 0.0);
        let det = p[0][0] * p[1][1] - p[0][1] * p[1][0];
        assert!(det >= -1e-9);
    }

    assert!(invert_matrix(&[[1.0, 2.0], [2.0, 4.0]]).is_err());
    let inv = invert_matrix(&[[2.0, 0.0], [0.0, 4.0]]).unwrap();
    assert!((inv[0][0] - 0.5).abs() < 1e-6);
    assert!((inv[1][1] - 0.25).abs() < 1e-6);
}
