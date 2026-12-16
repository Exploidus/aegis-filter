//! Asynchronous Out-of-Sequence Measurement (OOSM) retroactive fusion buffer.
//!
//! Supports delayed sensor packets (e.g. GPS fixes arriving 100-200ms late over CAN/UART)
//! using a fixed-capacity `#![no_std]` ring buffer and Joseph-stabilized retroactive updates.

use crate::common::{FilterError, Real};
use crate::linear::{invert_matrix, LinearKalmanFilter};

/// `(z, H, R, gate_sigma)` tuple stored alongside a history snapshot.
pub type BufferedMeasurement<const N: usize, const M: usize> =
    ([Real; M], [[Real; N]; M], [[Real; M]; M], Option<Real>);

/// Snapshot of a filter step stored in the `#![no_std]` OOSM ring buffer.
#[derive(Debug, Clone, Copy)]
pub struct HistoryEntry<const N: usize, const M: usize> {
    pub timestamp: Real,
    pub state: [Real; N],
    pub cov: [[Real; N]; N],
    /// Transition `F` and process noise `Q` that led *to* this step from the previous step.
    pub f_from_prev: [[Real; N]; N],
    pub q_from_prev: [[Real; N]; N],
    /// Optional measurement applied at `timestamp`: `(z, h_mat, r_mat, gate_sigma)`.
    pub measurement: Option<BufferedMeasurement<N, M>>,
}

impl<const N: usize, const M: usize> HistoryEntry<N, M> {
    const fn empty() -> Self {
        Self {
            timestamp: 0.0,
            state: [0.0; N],
            cov: [[0.0; N]; N],
            f_from_prev: [[0.0; N]; N],
            q_from_prev: [[0.0; N]; N],
            measurement: None,
        }
    }
}

/// Fixed-capacity `#![no_std]` Out-of-Sequence Measurement (OOSM) retroactive fusion buffer.
#[derive(Debug, Clone)]
pub struct OosmBuffer<const N: usize, const M: usize, const CAP: usize> {
    ring: [HistoryEntry<N, M>; CAP],
    head: usize,
    len: usize,
}

impl<const N: usize, const M: usize, const CAP: usize> Default for OosmBuffer<N, M, CAP> {
    fn default() -> Self {
        Self::new()
    }
}

impl<const N: usize, const M: usize, const CAP: usize> OosmBuffer<N, M, CAP> {
    pub const fn new() -> Self {
        Self {
            ring: [HistoryEntry::empty(); CAP],
            head: 0,
            len: 0,
        }
    }

    pub const fn len(&self) -> usize {
        self.len
    }

    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    fn slot(&self, logical_idx: usize) -> usize {
        if self.len < CAP {
            logical_idx
        } else {
            (self.head + logical_idx) % CAP
        }
    }

    /// Returns the most recent `(state, cov)` in the buffer, if non-empty.
    pub fn latest(&self) -> Option<(&[Real; N], &[[Real; N]; N])> {
        if self.len == 0 {
            return None;
        }
        let idx = self.slot(self.len - 1);
        Some((&self.ring[idx].state, &self.ring[idx].cov))
    }

    /// Records a chronological step `(timestamp, state, cov, f_from_prev, q_from_prev, measurement)`
    /// into the static ring buffer, overwriting the oldest entry when `CAP` is reached.
    pub fn record_step(
        &mut self,
        timestamp: Real,
        state: [Real; N],
        cov: [[Real; N]; N],
        f_from_prev: [[Real; N]; N],
        q_from_prev: [[Real; N]; N],
        measurement: Option<BufferedMeasurement<N, M>>,
    ) -> Result<(), FilterError> {
        if CAP == 0 || !timestamp.is_finite() {
            return Err(FilterError::InvalidParameter);
        }
        if self.len > 0 {
            let prev_idx = self.slot(self.len - 1);
            if timestamp < self.ring[prev_idx].timestamp {
                return Err(FilterError::InvalidParameter);
            }
        }
        let entry = HistoryEntry {
            timestamp,
            state,
            cov,
            f_from_prev,
            q_from_prev,
            measurement,
        };
        if self.len < CAP {
            self.ring[self.len] = entry;
            self.len += 1;
        } else {
            self.ring[self.head] = entry;
            self.head = (self.head + 1) % CAP;
        }
        Ok(())
    }

    /// Applies an out-of-sequence measurement `(meas_timestamp, z, h_mat, r_mat, gate_sigma)`
    /// at the matching historical snapshot (`t <= meas_timestamp`) and retroactively
    /// re-propagates all subsequent buffered transitions and measurements up to the latest timestamp.
    pub fn apply_oosm(
        &mut self,
        meas_timestamp: Real,
        z: &[Real; M],
        h_mat: [[Real; N]; M],
        r_mat: [[Real; M]; M],
        gate_sigma: Option<Real>,
    ) -> Result<([Real; N], [[Real; N]; N]), FilterError> {
        if self.len == 0 || !meas_timestamp.is_finite() {
            return Err(FilterError::InvalidParameter);
        }
        let oldest_slot = self.slot(0);
        if meas_timestamp < self.ring[oldest_slot].timestamp {
            return Err(FilterError::InvalidParameter);
        }

        // Find the latest snapshot with timestamp <= meas_timestamp.
        let mut target_logical = 0usize;
        for i in 0..self.len {
            let s = self.slot(i);
            if self.ring[s].timestamp <= meas_timestamp {
                target_logical = i;
            } else {
                break;
            }
        }

        let target_slot = self.slot(target_logical);
        let base = self.ring[target_slot];

        // Apply the delayed measurement at `target_slot` using Joseph-stabilized LinearKalmanFilter.
        let (mut cur_x, mut cur_p) = joseph_update(
            base.state,
            base.cov,
            z,
            h_mat,
            r_mat,
            gate_sigma,
            base.f_from_prev,
            base.q_from_prev,
        )?;
        self.ring[target_slot].state = cur_x;
        self.ring[target_slot].cov = cur_p;

        // Re-propagate forward through all subsequent buffered steps.
        for i in (target_logical + 1)..self.len {
            let s = self.slot(i);
            let step = self.ring[s];
            let mut lkf = LinearKalmanFilter::new(
                cur_x,
                cur_p,
                step.f_from_prev,
                step.q_from_prev,
                h_mat,
                r_mat,
            )?;
            lkf.predict()?;
            cur_x = lkf.x;
            cur_p = lkf.p;

            if let Some((mz, mh, mr, mg)) = step.measurement {
                (cur_x, cur_p) = joseph_update(
                    cur_x,
                    cur_p,
                    &mz,
                    mh,
                    mr,
                    mg,
                    step.f_from_prev,
                    step.q_from_prev,
                )?;
            }
            self.ring[s].state = cur_x;
            self.ring[s].cov = cur_p;
        }

        Ok((cur_x, cur_p))
    }
}

#[allow(clippy::too_many_arguments, clippy::needless_range_loop)]
fn joseph_update<const N: usize, const M: usize>(
    state: [Real; N],
    cov: [[Real; N]; N],
    z: &[Real; M],
    h_mat: [[Real; N]; M],
    r_mat: [[Real; M]; M],
    gate_sigma: Option<Real>,
    f_dummy: [[Real; N]; N],
    q_dummy: [[Real; N]; N],
) -> Result<([Real; N], [[Real; N]; N]), FilterError> {
    // Check invertibility of innovation covariance explicitly so callers get clean FilterError.
    let mut s_mat = [[0.0 as Real; M]; M];
    for i in 0..M {
        for j in 0..M {
            let mut hp_ht = 0.0 as Real;
            for k in 0..N {
                let mut hp_ik = 0.0 as Real;
                for l in 0..N {
                    hp_ik += h_mat[i][l] * cov[l][k];
                }
                hp_ht += hp_ik * h_mat[j][k];
            }
            s_mat[i][j] = hp_ht + r_mat[i][j];
        }
    }
    let _ = invert_matrix(&s_mat)?;
    let mut lkf = LinearKalmanFilter::new(state, cov, f_dummy, q_dummy, h_mat, r_mat)?;
    lkf.update(z, gate_sigma)?;
    Ok((lkf.x, lkf.p))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[allow(clippy::needless_range_loop)]
    fn oosm_retroactive_update_matches_in_order_fusion() {
        let dt = 0.1;
        let f = [[1.0, dt], [0.0, 1.0]];
        let q = [[0.002, 0.0], [0.0, 0.002]];
        let h = [[1.0, 0.0]];
        let r = [[0.1]];
        let x0 = [0.0, 1.0];
        let p0 = [[1.0, 0.0], [0.0, 1.0]];

        // Ground-truth in-order filter:
        // t=0.0 init, t=0.1 predict + meas(0.12), t=0.2 predict (delayed meas 0.25), t=0.3 predict + meas(0.31)
        let mut ref_kf = LinearKalmanFilter::new(x0, p0, f, q, h, r).unwrap();
        let mut buf: OosmBuffer<2, 1, 8> = OosmBuffer::new();
        buf.record_step(0.0, x0, p0, f, q, None).unwrap();

        // t = 0.1
        ref_kf.predict().unwrap();
        ref_kf.update(&[0.12], None).unwrap();
        // Record step in OOSM without delayed t=0.2 measurement yet
        let mut live_kf = LinearKalmanFilter::new(x0, p0, f, q, h, r).unwrap();
        live_kf.predict().unwrap();
        live_kf.update(&[0.12], None).unwrap();
        buf.record_step(0.1, live_kf.x, live_kf.p, f, q, Some(([0.12], h, r, None)))
            .unwrap();

        // t = 0.2 (in-order gets 0.25; live skips it because packet is delayed)
        ref_kf.predict().unwrap();
        ref_kf.update(&[0.25], None).unwrap();
        live_kf.predict().unwrap();
        buf.record_step(0.2, live_kf.x, live_kf.p, f, q, None)
            .unwrap();

        // t = 0.3
        ref_kf.predict().unwrap();
        ref_kf.update(&[0.31], None).unwrap();
        live_kf.predict().unwrap();
        live_kf.update(&[0.31], None).unwrap();
        buf.record_step(0.3, live_kf.x, live_kf.p, f, q, Some(([0.31], h, r, None)))
            .unwrap();

        // Now delayed t = 0.2 measurement (0.25) arrives at t = 0.3!
        let (x_oosm, p_oosm) = buf.apply_oosm(0.2, &[0.25], h, r, None).unwrap();

        for i in 0..2 {
            assert!((x_oosm[i] - ref_kf.x[i]).abs() < 1e-10);
            for j in 0..2 {
                assert!((p_oosm[i][j] - ref_kf.p[i][j]).abs() < 1e-10);
            }
        }
    }

    #[test]
    fn oosm_ring_buffer_bounds_memory_and_rejects_expired_timestamps() {
        let f = [[1.0]];
        let q = [[0.01]];
        let h = [[1.0]];
        let r = [[0.1]];
        let mut buf: OosmBuffer<1, 1, 3> = OosmBuffer::new();
        for t in 1..=5 {
            buf.record_step(t as Real, [0.0], [[1.0]], f, q, None)
                .unwrap();
        }
        assert_eq!(buf.len(), 3);
        // Timestamp 1.0 was evicted (oldest is 3.0)
        assert!(matches!(
            buf.apply_oosm(1.0, &[0.5], h, r, None),
            Err(FilterError::InvalidParameter)
        ));
    }
}
