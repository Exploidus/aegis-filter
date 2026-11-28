use aegis_filter::{
    quaternion_from_rotation_vector_exact, FilterError, GibbsVector, MekfNoiseParameters,
    MultiplicativeExtendedKalmanFilter, Quaternion, Vector3, QUATERNION_NORM_TOLERANCE,
};

fn default_cov(att_var: f64, bias_var: f64) -> [[f64; 6]; 6] {
    let mut p = [[0.0; 6]; 6];
    for i in 0..3 {
        p[i][i] = att_var;
        p[i + 3][i + 3] = bias_var;
    }
    p
}

fn diag3(v: f64) -> [[f64; 3]; 3] {
    [[v, 0.0, 0.0], [0.0, v, 0.0], [0.0, 0.0, v]]
}

fn attitude_angle_error(a: &Quaternion, b: &Quaternion) -> f64 {
    let dot = (a.w * b.w + a.x * b.x + a.y * b.y + a.z * b.z)
        .abs()
        .clamp(-1.0, 1.0);
    2.0 * dot.acos()
}

#[test]
fn gibbs_vector_roundtrip_and_gimbal_lock_free() {
    let g = GibbsVector::new(0.15, -0.25, 0.35);
    let q = g.to_unit_quaternion().expect("valid gibbs conversion");
    assert!((q.norm() - 1.0).abs() < 1e-12);

    let g_back = GibbsVector::from_error_quaternion(&q).expect("valid error quaternion");
    assert!((g.x - g_back.x).abs() < 1e-12);
    assert!((g.y - g_back.y).abs() < 1e-12);
    assert!((g.z - g_back.z).abs() < 1e-12);

    // 90-degree pitch rotation (classic Euler gimbal lock) must remain singularity-free
    let pitch_90 = quaternion_from_rotation_vector_exact(&Vector3::new(
        0.0,
        core::f64::consts::FRAC_PI_2,
        0.0,
    ))
    .expect("exact 90-deg rotation");
    let g_pitch = GibbsVector::from_error_quaternion(&pitch_90).expect("90-deg gibbs valid");
    let q_pitch_back = g_pitch
        .to_unit_quaternion()
        .expect("90-deg gibbs roundtrip valid");
    assert!(attitude_angle_error(&pitch_90, &q_pitch_back) < 1e-12);
}

#[test]
fn high_agility_3d_tumbling_tracks_attitude_bias_and_norm_invariant() {
    let noise = MekfNoiseParameters::new(1e-3, 1e-4).expect("valid noise params");
    let init_cov = default_cov(0.25, 0.05);

    // Start with an initial attitude offset (~25 deg) and unknown gyro bias
    let initial_est =
        quaternion_from_rotation_vector_exact(&Vector3::new(0.2, -0.3, 0.15)).expect("init q");
    let mut mekf =
        MultiplicativeExtendedKalmanFilter::new(initial_est, Vector3::ZERO, init_cov, noise, 10)
            .expect("valid mekf");

    let mut q_true = Quaternion::IDENTITY;
    let true_bias = Vector3::new(0.08, -0.05, 0.12);
    let dt = 0.005;

    let ref_sun = Vector3::new(1.0, 0.0, 0.0);
    let ref_mag = Vector3::new(0.0, 0.6, 0.8);
    let meas_cov = diag3(1e-4);

    for step in 0..600 {
        let t = (step as f64) * dt;
        // High angular velocity multi-axis tumbling (up to ~10 rad/s combined)
        let omega_true = Vector3::new(
            5.0 + 2.0 * (3.0 * t).sin(),
            -6.5 + 1.5 * (2.5 * t).cos(),
            4.5 * (4.0 * t).sin() + 3.0,
        );

        let dtheta_true = omega_true.scale(dt);
        let dq_true = quaternion_from_rotation_vector_exact(&dtheta_true).expect("true step");
        q_true = q_true.multiply(&dq_true).normalized().expect("norm true q");

        let gyro_meas = omega_true.add(&true_bias);
        mekf.predict(&gyro_meas, dt).expect("predict succeeds");

        // Enforce and check norm invariant at every step
        let norm = mekf
            .verify_norm_invariant()
            .expect("norm invariant must hold during tumbling");
        assert!((norm - 1.0).abs() <= QUATERNION_NORM_TOLERANCE);

        let gate = if step < 150 { Some(50.0) } else { Some(5.0) };

        if step % 2 == 0 {
            let sun_body = q_true.unrotate_vector(&ref_sun);
            mekf.update_vector(&sun_body, &ref_sun, meas_cov, gate)
                .expect("sun vector update");
        }
        if step % 3 == 0 {
            let mag_body = q_true.unrotate_vector(&ref_mag);
            mekf.update_vector(&mag_body, &ref_mag, meas_cov, gate)
                .expect("mag vector update");
        }

        let norm_post = mekf
            .verify_norm_invariant()
            .expect("norm invariant must hold after update");
        assert!((norm_post - 1.0).abs() <= QUATERNION_NORM_TOLERANCE);
    }

    let final_err = attitude_angle_error(&mekf.attitude, &q_true);
    assert!(
        final_err < 0.02,
        "expected attitude error < 0.02 rad, got {final_err}"
    );
    assert!((mekf.gyro_bias.x - true_bias.x).abs() < 0.02);
    assert!((mekf.gyro_bias.y - true_bias.y).abs() < 0.02);
    assert!((mekf.gyro_bias.z - true_bias.z).abs() < 0.02);
}

#[test]
fn quaternion_norm_drift_correction_and_divergence_error() {
    let noise = MekfNoiseParameters::new(1e-3, 1e-4).expect("valid noise");
    let mut mekf = MultiplicativeExtendedKalmanFilter::new(
        Quaternion::IDENTITY,
        Vector3::ZERO,
        default_cov(0.1, 0.01),
        noise,
        5,
    )
    .expect("valid mekf");

    // Small drift within QUATERNION_DIVERGENCE_LIMIT (1e-2) should be repaired by enforce_unit_norm
    mekf.attitude.w = 1.0 + 5e-4;
    assert_eq!(
        mekf.verify_norm_invariant(),
        Err(FilterError::NumericalInstability)
    );
    mekf.enforce_unit_norm()
        .expect("minor drift should renormalize");
    assert!(mekf.verify_norm_invariant().is_ok());

    // Large divergence (> 1e-2) must fail loudly with NumericalInstability
    mekf.attitude.w = 1.05;
    assert_eq!(
        mekf.verify_norm_invariant(),
        Err(FilterError::NumericalInstability)
    );
    assert_eq!(
        mekf.enforce_unit_norm(),
        Err(FilterError::NumericalInstability)
    );
}

#[test]
fn outlier_gating_rejects_corrupted_measurements() {
    let noise = MekfNoiseParameters::new(1e-3, 1e-4).expect("valid noise");
    let mut mekf = MultiplicativeExtendedKalmanFilter::new(
        Quaternion::IDENTITY,
        Vector3::ZERO,
        default_cov(1e-3, 1e-4),
        noise,
        5,
    )
    .expect("valid mekf");

    let ref_vec = Vector3::new(1.0, 0.0, 0.0);
    let outlier_vec = Vector3::new(-1.0, 0.0, 0.0);
    let err_vec = mekf.update_vector(&outlier_vec, &ref_vec, diag3(1e-4), Some(3.0));
    assert_eq!(err_vec, Err(FilterError::MeasurementGated));

    let outlier_q = quaternion_from_rotation_vector_exact(&Vector3::new(0.0, 0.0, 1.5))
        .expect("outlier quaternion");
    let err_q = mekf.update_quaternion(&outlier_q, diag3(1e-4), Some(3.0));
    assert_eq!(err_q, Err(FilterError::MeasurementGated));
}
