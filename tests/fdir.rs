#[cfg(test)]
mod fdir_edge_cases {
    use aegis_filter::{
        ErrorStateKalmanFilter, EskfNoiseParameters, EskfNominalState, FilterError, FloatOps,
        FusionStatus, LinearKalmanFilter, MultiSensorFusion1D, Quaternion, Real,
        ScalarKalmanFilter, SensorMeasurement, SensorSource, Vector3,
    };

    #[cfg(feature = "single-precision")]
    const TOL: Real = 1e-3;
    #[cfg(not(feature = "single-precision"))]
    const TOL: Real = 1e-7;

    #[test]
    fn test_imu_complete_dropout_zero_readings_protects_odometry() {
        let init_state = EskfNominalState::new(
            Vector3::new(0.0, 0.0, 100.0),
            Vector3::new(10.0, 0.0, 0.0),
            Quaternion::IDENTITY,
            Vector3::ZERO,
            Vector3::ZERO,
        );
        let cov_diag = [0.1; 15];
        let noise = EskfNoiseParameters::new(0.01, 0.001, 0.0001, 0.00001);
        let mut eskf = ErrorStateKalmanFilter::new(
            init_state,
            cov_diag,
            noise,
            Vector3::new(0.0, 0.0, -9.80665),
        )
        .expect("Failed to initialize ESKF");

        let dt = 0.01;

        let nominal_accel = Vector3::new(0.0, 0.0, 9.80665);
        let nominal_gyro = Vector3::ZERO;
        for _ in 0..20 {
            eskf.predict(&nominal_accel, &nominal_gyro, dt)
                .expect("Nominal prediction must succeed");
        }
        assert!((eskf.state().position.z - 100.0).abs_val() < 0.1);

        let zero_accel = Vector3::ZERO;
        let zero_gyro = Vector3::ZERO;

        for _ in 0..50 {
            eskf.predict(&zero_accel, &zero_gyro, dt)
                .expect("IMU zero-reading prediction must never crash");
        }

        assert!(eskf.state().position.is_valid());
        assert!(eskf.state().velocity.is_valid());
        assert!(eskf.state().attitude.norm().is_valid_float());
        assert!(
            eskf.is_well_conditioned(),
            "Covariance must remain well-conditioned after IMU dropouts"
        );

        let corrupt_gps = Vector3::new(0.0, 0.0, 0.0);
        let gate_res = eskf.update_position(&corrupt_gps, 0.5, Some(3.0));
        assert_eq!(
            gate_res,
            Err(FilterError::MeasurementGated),
            "Corrupt GPS drop during IMU blackout must be rejected by Chi-square gate"
        );

        assert!(eskf.state().position.z > 50.0);

        let valid_pos = Vector3::new(
            eskf.state().position.x,
            eskf.state().position.y,
            eskf.state().position.z + 0.1,
        );
        eskf.update_position(&valid_pos, 0.2, Some(3.0))
            .expect("Valid GPS update after dropout must be fused cleanly");
    }

    #[test]
    fn test_fdir_sensor_zero_reading_dropout_and_quarantine_protection() {
        // Multi-sensor fusion engine with 3 redundant altimeters on an aircraft
        let mut fusion =
            MultiSensorFusion1D::<3>::new(200.0, 1.0, 0.01).expect("Failed to initialize fusion");

        let gps = SensorSource::new(1, 0.5, 3).unwrap().with_auto_recovery(3);
        let baro = SensorSource::new(2, 0.2, 5).unwrap();
        let lidar = SensorSource::new(3, 0.05, 3).unwrap();

        fusion.register_sensor(gps).unwrap();
        fusion.register_sensor(baro).unwrap();
        fusion.register_sensor(lidar).unwrap();

        for _ in 0..5 {
            fusion.predict(0.0).unwrap();
            assert_eq!(
                fusion
                    .fuse(SensorMeasurement {
                        sensor_id: 1,
                        value: 200.1
                    })
                    .unwrap(),
                FusionStatus::Fused
            );
            assert_eq!(
                fusion
                    .fuse(SensorMeasurement {
                        sensor_id: 2,
                        value: 199.95
                    })
                    .unwrap(),
                FusionStatus::Fused
            );
            assert_eq!(
                fusion
                    .fuse(SensorMeasurement {
                        sensor_id: 3,
                        value: 200.02
                    })
                    .unwrap(),
                FusionStatus::Fused
            );
        }

        let pre_failure_altitude = fusion.state();
        let pre_failure_variance = fusion.variance();

        let st1 = fusion
            .fuse(SensorMeasurement {
                sensor_id: 1,
                value: 0.0,
            })
            .unwrap();
        assert_eq!(st1, FusionStatus::Gated);
        assert_eq!(fusion.is_sensor_quarantined(1), Some(false));
        assert!((fusion.state() - pre_failure_altitude).abs_val() < TOL);

        let st2 = fusion
            .fuse(SensorMeasurement {
                sensor_id: 1,
                value: 0.0,
            })
            .unwrap();
        assert_eq!(st2, FusionStatus::Gated);

        let st3 = fusion
            .fuse(SensorMeasurement {
                sensor_id: 1,
                value: 0.0,
            })
            .unwrap();
        assert_eq!(st3, FusionStatus::Quarantined);
        assert_eq!(fusion.is_sensor_quarantined(1), Some(true));
        assert_eq!(fusion.sensor_health(1), Some(0.0));

        for _ in 0..20 {
            let ignored = fusion
                .fuse(SensorMeasurement {
                    sensor_id: 1,
                    value: 0.0,
                })
                .unwrap();
            assert_eq!(ignored, FusionStatus::IgnoredQuarantined);
        }

        for step in 1..=10 {
            let alt_true = 200.0 + (step as Real) * 0.5;
            fusion.predict(0.5).unwrap();

            let s2 = fusion
                .fuse(SensorMeasurement {
                    sensor_id: 2,
                    value: alt_true - 0.05,
                })
                .unwrap();
            let s3 = fusion
                .fuse(SensorMeasurement {
                    sensor_id: 3,
                    value: alt_true + 0.02,
                })
                .unwrap();
            assert_eq!(s2, FusionStatus::Fused);
            assert_eq!(s3, FusionStatus::Fused);

            // Quarantined GPS continues sending 0.0, still safely ignored
            let s1 = fusion
                .fuse(SensorMeasurement {
                    sensor_id: 1,
                    value: 0.0,
                })
                .unwrap();
            assert_eq!(s1, FusionStatus::IgnoredQuarantined);
        }

        assert!((fusion.state() - 205.0).abs_val() < 0.5);
        assert!(fusion.variance() < pre_failure_variance + 1.0);
    }

    #[test]
    fn test_high_frequency_oscillatory_sensor_spikes_quarantine() {
        let mut fusion = MultiSensorFusion1D::<2>::new(50.0, 1.0, 0.01).unwrap();
        let sensor = SensorSource::new(1, 0.2, 2).unwrap();
        fusion.register_sensor(sensor).unwrap();

        let st1 = fusion
            .fuse(SensorMeasurement {
                sensor_id: 1,
                value: 1050.0,
            })
            .unwrap();
        assert_eq!(st1, FusionStatus::Gated);
        assert_eq!(fusion.sensor_health(1), Some(0.5));

        let st2 = fusion
            .fuse(SensorMeasurement {
                sensor_id: 1,
                value: -950.0,
            })
            .unwrap();
        assert_eq!(st2, FusionStatus::Quarantined);
        assert_eq!(fusion.sensor_health(1), Some(0.0));
        assert_eq!(fusion.is_sensor_quarantined(1), Some(true));

        let state_before = fusion.state();
        let var_before = fusion.variance();

        for i in 0..500 {
            let spike = if i % 2 == 0 {
                50.0 + 500.0
            } else {
                50.0 - 500.0
            };
            let res = fusion
                .fuse(SensorMeasurement {
                    sensor_id: 1,
                    value: spike,
                })
                .unwrap();
            assert_eq!(res, FusionStatus::IgnoredQuarantined);
        }

        assert_eq!(fusion.state(), state_before);
        assert_eq!(fusion.variance(), var_before);
    }

    #[test]
    fn test_oscillatory_chattering_near_gate_boundary_health_degradation() {
        let mut fusion = MultiSensorFusion1D::<1>::new(0.0, 1.0, 0.01).unwrap();
        let sensor = SensorSource::new(1, 0.2, 5).unwrap();
        fusion.register_sensor(sensor).unwrap();

        let mut health_scores = [0.0; 6];
        for item in &mut health_scores {
            let _ = fusion
                .fuse(SensorMeasurement {
                    sensor_id: 1,
                    value: 50.0,
                })
                .unwrap();
            let _ = fusion
                .fuse(SensorMeasurement {
                    sensor_id: 1,
                    value: 0.01,
                })
                .unwrap();
            *item = fusion.sensor_health(1).unwrap();
        }

        assert!(
            health_scores[5] < health_scores[0],
            "Chattering must degrade health score"
        );
        assert!(health_scores[5] < 0.4);
    }

    #[test]
    fn test_multi_dim_high_frequency_spikes_mahalanobis_gating() {
        // 2D Tracking filter: state = [x, vx], measurement = [x]
        let dt: Real = 0.1;
        let f = [[1.0, dt], [0.0, 1.0]];
        let q = [[0.01, 0.0], [0.0, 0.01]];
        let h = [[1.0, 0.0]];
        let r = [[0.2]];

        let mut filter = LinearKalmanFilter::<2, 1>::new_resilient(
            [10.0, 1.0],
            [[1.0, 0.0], [0.0, 1.0]],
            f,
            q,
            h,
            r,
        )
        .expect("Failed to create resilient filter");

        let initial_x = filter.x;
        let initial_p = filter.p;

        for step in 0..100 {
            let spike_val = if step % 2 == 0 { 500.0 } else { -500.0 };
            let res = filter.update(&[spike_val], None);
            assert_eq!(
                res,
                Err(FilterError::MeasurementGated),
                "Oscillatory spike must be gated by Mahalanobis gate"
            );
        }

        assert_eq!(filter.x, initial_x);
        assert_eq!(filter.p, initial_p);
    }

    #[test]
    fn test_corrupted_covariance_inputs_non_positive_definite_noise() {
        assert_eq!(
            SensorSource::new(1, -0.01, 3).err(),
            Some(FilterError::InvalidParameter)
        );
        assert_eq!(
            SensorSource::new(1, -100.0, 3).err(),
            Some(FilterError::InvalidParameter)
        );

        assert_eq!(
            SensorSource::new(1, 0.0, 3).err(),
            Some(FilterError::InvalidParameter)
        );

        assert_eq!(
            SensorSource::new(1, Real::NAN, 3).err(),
            Some(FilterError::InvalidParameter)
        );
        assert_eq!(
            SensorSource::new(1, Real::INFINITY, 3).err(),
            Some(FilterError::InvalidParameter)
        );
        assert_eq!(
            SensorSource::new(1, Real::NEG_INFINITY, 3).err(),
            Some(FilterError::InvalidParameter)
        );

        let valid_sensor = SensorSource::new(1, 0.5, 3).unwrap();
        assert_eq!(
            valid_sensor.with_gate_threshold(0.0).err(),
            Some(FilterError::InvalidParameter)
        );
        assert_eq!(
            valid_sensor.with_gate_threshold(-2.5).err(),
            Some(FilterError::InvalidParameter)
        );
        assert_eq!(
            valid_sensor.with_gate_threshold(Real::NAN).err(),
            Some(FilterError::InvalidParameter)
        );

        assert_eq!(
            ScalarKalmanFilter::new(0.0, 1.0, 0.01, 0.0).err(),
            Some(FilterError::InvalidCovariance)
        );
        assert_eq!(
            ScalarKalmanFilter::new(0.0, 1.0, 0.01, -1.0).err(),
            Some(FilterError::InvalidCovariance)
        );
    }

    #[test]
    fn test_corrupted_noise_variance_in_eskf_odometry() {
        let init_state = EskfNominalState::new(
            Vector3::new(0.0, 0.0, 10.0),
            Vector3::ZERO,
            Quaternion::IDENTITY,
            Vector3::ZERO,
            Vector3::ZERO,
        );
        let cov_diag = [0.1; 15];
        let noise = EskfNoiseParameters::new(0.01, 0.001, 0.0001, 0.00001);
        let mut eskf = ErrorStateKalmanFilter::new(
            init_state,
            cov_diag,
            noise,
            Vector3::new(0.0, 0.0, -9.80665),
        )
        .unwrap();

        let pos = Vector3::new(0.0, 0.0, 10.0);
        let vel = Vector3::ZERO;

        assert_eq!(
            eskf.update_position(&pos, -0.5, Some(3.0)),
            Err(FilterError::NonFiniteInput)
        );
        assert_eq!(
            eskf.update_position(&pos, 0.0, Some(3.0)),
            Err(FilterError::NonFiniteInput)
        );
        assert_eq!(
            eskf.update_position(&pos, Real::NAN, Some(3.0)),
            Err(FilterError::NonFiniteInput)
        );

        assert_eq!(
            eskf.update_velocity(&vel, -0.1, Some(3.0)),
            Err(FilterError::NonFiniteInput)
        );
        assert_eq!(
            eskf.update_velocity(&vel, Real::INFINITY, Some(3.0)),
            Err(FilterError::NonFiniteInput)
        );

        assert_eq!(
            eskf.update_altimeter(10.0, -1.0, Some(3.0)),
            Err(FilterError::NonFiniteInput)
        );

        assert!((eskf.state().position.z - 10.0).abs_val() < TOL);
    }

    #[test]
    fn test_non_positive_definite_multidim_noise_covariance() {
        let f = [[1.0, 0.1], [0.0, 1.0]];
        let p = [[1.0, 0.0], [0.0, 1.0]];
        let q = [[0.01, 0.0], [0.0, 0.01]];
        let h = [[1.0, 0.0], [0.0, 1.0]];

        let r_corrupted = [[-0.5, 0.0], [0.0, 0.5]];
        let res = LinearKalmanFilter::<2, 2>::new([0.0, 0.0], p, f, q, h, r_corrupted);
        assert_eq!(
            res.err(),
            Some(FilterError::InvalidCovariance),
            "Negative diagonal covariance must be rejected at initialization"
        );
    }

    #[test]
    fn test_fdir_full_lifecycle_and_auto_recovery_handover() {
        let mut fusion = MultiSensorFusion1D::<2>::new(100.0, 1.0, 0.01).unwrap();
        let s1 = SensorSource::new(1, 0.2, 2).unwrap().with_auto_recovery(3);
        let s2 = SensorSource::new(2, 0.5, 5).unwrap();

        fusion.register_sensor(s1).unwrap();
        fusion.register_sensor(s2).unwrap();

        assert_eq!(
            fusion
                .fuse(SensorMeasurement {
                    sensor_id: 1,
                    value: 100.05
                })
                .unwrap(),
            FusionStatus::Fused
        );

        assert_eq!(
            fusion
                .fuse(SensorMeasurement {
                    sensor_id: 1,
                    value: 500.0
                })
                .unwrap(),
            FusionStatus::Gated
        );
        assert_eq!(
            fusion
                .fuse(SensorMeasurement {
                    sensor_id: 1,
                    value: 500.0
                })
                .unwrap(),
            FusionStatus::Quarantined
        );
        assert_eq!(fusion.is_sensor_quarantined(1), Some(true));

        assert_eq!(
            fusion
                .fuse(SensorMeasurement {
                    sensor_id: 1,
                    value: 100.02
                })
                .unwrap(),
            FusionStatus::IgnoredQuarantined
        );
        assert_eq!(
            fusion
                .fuse(SensorMeasurement {
                    sensor_id: 1,
                    value: 300.0
                })
                .unwrap(),
            FusionStatus::IgnoredQuarantined
        );
        assert_eq!(fusion.sensor(1).unwrap().consecutive_healthy, 0);

        assert_eq!(
            fusion
                .fuse(SensorMeasurement {
                    sensor_id: 1,
                    value: 100.01
                })
                .unwrap(),
            FusionStatus::IgnoredQuarantined
        );
        assert_eq!(
            fusion
                .fuse(SensorMeasurement {
                    sensor_id: 1,
                    value: 100.02
                })
                .unwrap(),
            FusionStatus::IgnoredQuarantined
        );
        assert_eq!(
            fusion
                .fuse(SensorMeasurement {
                    sensor_id: 1,
                    value: 100.01
                })
                .unwrap(),
            FusionStatus::Recovered
        );
        assert_eq!(fusion.is_sensor_quarantined(1), Some(false));
        assert_eq!(fusion.sensor_health(1), Some(0.5));

        assert_eq!(
            fusion
                .fuse(SensorMeasurement {
                    sensor_id: 1,
                    value: 100.03
                })
                .unwrap(),
            FusionStatus::Fused
        );
        assert_eq!(fusion.sensor_health(1), Some(0.6));
    }

    #[test]
    fn test_all_sensors_quarantined_dead_reckoning_fallback() {
        let mut fusion = MultiSensorFusion1D::<2>::new(0.0, 1.0, 0.05).unwrap();
        let s1 = SensorSource::new(1, 0.2, 1).unwrap();
        let s2 = SensorSource::new(2, 0.3, 1).unwrap();

        fusion.register_sensor(s1).unwrap();
        fusion.register_sensor(s2).unwrap();

        assert_eq!(
            fusion
                .fuse(SensorMeasurement {
                    sensor_id: 1,
                    value: 1000.0
                })
                .unwrap(),
            FusionStatus::Quarantined
        );
        assert_eq!(
            fusion
                .fuse(SensorMeasurement {
                    sensor_id: 2,
                    value: -1000.0
                })
                .unwrap(),
            FusionStatus::Quarantined
        );

        assert_eq!(fusion.is_sensor_quarantined(1), Some(true));
        assert_eq!(fusion.is_sensor_quarantined(2), Some(true));

        let velocity: Real = 2.0;
        for _ in 0..10 {
            fusion.predict(velocity).unwrap();
            assert_eq!(
                fusion
                    .fuse(SensorMeasurement {
                        sensor_id: 1,
                        value: 999.0
                    })
                    .unwrap(),
                FusionStatus::IgnoredQuarantined
            );
            assert_eq!(
                fusion
                    .fuse(SensorMeasurement {
                        sensor_id: 2,
                        value: -999.0
                    })
                    .unwrap(),
                FusionStatus::IgnoredQuarantined
            );
        }

        assert!((fusion.state() - 20.0).abs_val() < TOL);
        assert!(fusion.variance() > 1.0);
    }

    #[test]
    #[cfg(feature = "ffi")]
    fn test_c_ffi_fdir_quarantine_and_corrupted_covariance() {
        use aegis_filter::ffi::{
            aegis_fusion4_fuse, aegis_fusion4_get_sensor_health, aegis_fusion4_get_state,
            aegis_fusion4_init, aegis_fusion4_is_sensor_quarantined, aegis_fusion4_predict,
            aegis_fusion4_register_sensor, AegisFusion4, AegisFusionStatusCode, AegisStatusCode,
        };
        use core::mem::MaybeUninit;

        unsafe {
            let mut fusion = MaybeUninit::<AegisFusion4>::uninit();
            let status = aegis_fusion4_init(fusion.as_mut_ptr(), 10.0, 1.0, 0.01);
            assert_eq!(status, AegisStatusCode::Ok);
            let mut fusion = fusion.assume_init();

            let status = aegis_fusion4_register_sensor(&mut fusion, 1, -0.5, 2, 3.0, 0);
            assert_eq!(status, AegisStatusCode::InvalidParameter);

            let status = aegis_fusion4_register_sensor(&mut fusion, 1, 0.2, 2, 3.0, 2);
            assert_eq!(status, AegisStatusCode::Ok);
            assert_eq!(aegis_fusion4_is_sensor_quarantined(&fusion, 1), 0);

            assert_eq!(aegis_fusion4_predict(&mut fusion, 1.0), AegisStatusCode::Ok);

            let mut f_status = AegisFusionStatusCode::UnregisteredSensor;
            assert_eq!(
                aegis_fusion4_fuse(&mut fusion, 1, 500.0, &mut f_status),
                AegisStatusCode::Ok
            );
            assert_eq!(f_status, AegisFusionStatusCode::Gated);

            assert_eq!(
                aegis_fusion4_fuse(&mut fusion, 1, 500.0, &mut f_status),
                AegisStatusCode::Ok
            );
            assert_eq!(f_status, AegisFusionStatusCode::Quarantined);
            assert_eq!(aegis_fusion4_is_sensor_quarantined(&fusion, 1), 1);
            assert_eq!(aegis_fusion4_get_sensor_health(&fusion, 1), 0.0);

            assert_eq!(
                aegis_fusion4_fuse(&mut fusion, 1, 500.0, &mut f_status),
                AegisStatusCode::Ok
            );
            assert_eq!(f_status, AegisFusionStatusCode::IgnoredQuarantined);

            assert!((aegis_fusion4_get_state(&fusion) - 11.0).abs_val() < 0.5);
        }
    }
}
