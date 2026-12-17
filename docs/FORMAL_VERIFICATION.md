# Formal Verification (Kani / CBMC)

`aegis-filter` includes Kani Rust model-checking proofs in [`src/verification.rs`](../src/verification.rs) to formally verify numerical safety invariants across bounded floating-point inputs.

## Proven Properties

| Harness | Property Verified |
| --- | --- |
| `verify_scalar_kalman_predict_preserves_psd` | Bounded finite inputs never produce `NaN`/`Inf` or non-positive variance after `predict()`. |
| `verify_scalar_kalman_update_preserves_psd_and_no_div_zero` | `ScalarKalmanFilter::update()` either fails closed cleanly or preserves finite state and `variance > 0` without division by zero. |
| `verify_linear_kalman_2x2_predict_update_psd` | 2x2 `LinearKalmanFilter` `predict()` and `update()` preserve symmetric, positive semi-definite covariance (`P[i][i] >= 0`, `det(P) >= 0`) and index bounds safety. |
| `verify_invert_matrix_2x2_no_div_zero` | `invert_matrix::<2>` rejects singular/ill-conditioned matrices without division by zero or panics. |

## Running Locally

```bash
cargo install --locked kani-verifier
cargo kani setup
cargo kani --tests
```
