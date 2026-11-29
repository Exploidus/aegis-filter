use aegis_filter::{
    DualRateFadingConfig, DualRateFadingKalmanFilter, FilterError, LinearKalmanFilter,
};

#[test]
fn step_function_acceleration_anomaly_adapts_and_recovers() {
    let dt = 0.1;
    let f = [[1.0, dt], [0.0, 1.0]];
    let h = [[1.0, 0.0]];
    let q_base = [[1e-4, 0.0], [0.0, 1e-4]];
    let r = [[0.04]];
    let init_p = [[1.0, 0.0], [0.0, 1.0]];
    let init_x = [0.0, 10.0];

    let mut fading = DualRateFadingKalmanFilter::<2, 1, 8>::new(
        init_x,
        init_p,
        f,
        h,
        q_base,
        r,
        DualRateFadingConfig::default(),
    )
    .expect("valid fading filter");

    let mut static_kf =
        LinearKalmanFilter::<2, 1>::new(init_x, init_p, f, q_base, h, r).expect("valid static kf");

    let mut true_pos = 0.0;
    let mut true_vel = 10.0;
    let mut max_lambda_during_burn = 1.0_f64;
    let mut max_q_scale_during_burn = 1.0_f64;
    let mut fading_burn_err_sum = 0.0;
    let mut static_burn_err_sum = 0.0;

    for step in 0..200 {
        let accel = if (40..100).contains(&step) { 6.0 } else { 0.0 };
        true_pos += true_vel * dt + 0.5 * accel * dt * dt;
        true_vel += accel * dt;

        fading.predict().expect("fading predict");
        static_kf.predict().expect("static predict");

        let z = [true_pos];
        let x_f = fading.update(&z, None).expect("fading update");
        let x_s = static_kf.update(&z, None).expect("static update");

        if (40..100).contains(&step) {
            max_lambda_during_burn = max_lambda_during_burn.max(fading.fading_factor());
            max_q_scale_during_burn = max_q_scale_during_burn.max(fading.q_scale());
            fading_burn_err_sum += (x_f[0] - true_pos).abs();
            static_burn_err_sum += (x_s[0] - true_pos).abs();
        }
    }

    assert!(
        max_lambda_during_burn > 1.5,
        "expected fast fading factor > 1.5 during step acceleration, got {max_lambda_during_burn}"
    );
    assert!(
        max_q_scale_during_burn > 2.0,
        "expected slow Q scaling > 2.0 during step acceleration, got {max_q_scale_during_burn}"
    );
    assert!(
        fading_burn_err_sum < static_burn_err_sum * 0.25,
        "expected fading filter error ({fading_burn_err_sum}) << static KF error ({static_burn_err_sum})"
    );

    // After 100 nominal post-burn steps, fading factor and q_scale should recover toward 1.0.
    assert!(fading.fading_factor() <= 1.05);
    assert!(fading.q_scale() < max_q_scale_during_burn);
    assert!((fading.state()[0] - true_pos).abs() < 0.5);
    assert!((fading.state()[1] - true_vel).abs() < 1.0);
}

#[test]
fn sliding_window_innovation_covariance_tracks_residual_energy() {
    let f = [[1.0]];
    let h = [[1.0]];
    let q_base = [[1e-3]];
    let r = [[1.0]];
    let init_p = [[1.0]];
    let init_x = [0.0];

    let mut filter = DualRateFadingKalmanFilter::<1, 1, 4>::new(
        init_x,
        init_p,
        f,
        h,
        q_base,
        r,
        DualRateFadingConfig::default(),
    )
    .expect("valid filter");

    for i in 0..4 {
        filter.predict().expect("predict");
        filter.update(&[(i + 1) as f64], None).expect("update");
    }

    let c_hat = filter.sliding_window_innovation_covariance();
    assert!(c_hat[0][0] > 0.0);
    assert!(filter.window_mean_nis() > 0.0);
}

#[test]
fn outlier_gating_and_config_validation() {
    let bad_cfg = DualRateFadingConfig {
        max_fading_factor: 0.5,
        ..Default::default()
    };
    assert_eq!(bad_cfg.validate(), Err(FilterError::InvalidParameter));

    let mut filter = DualRateFadingKalmanFilter::<1, 1, 4>::new(
        [0.0],
        [[1.0]],
        [[1.0]],
        [[1.0]],
        [[0.01]],
        [[0.01]],
        DualRateFadingConfig::default(),
    )
    .expect("valid filter");

    filter.predict().expect("predict");
    let gated = filter.update(&[100.0], Some(3.0));
    assert_eq!(gated, Err(FilterError::MeasurementGated));
    assert_eq!(filter.fading_factor(), 1.0);
}
