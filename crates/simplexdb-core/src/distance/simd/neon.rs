//! Arm NEON kernels.
//!
//! This module is only compiled when the target has NEON enabled, which is
//! true for every standard `aarch64` target (NEON is part of the base ARMv8-A
//! ISA). That makes it sound to call NEON intrinsics from these safe functions
//! without a runtime check.
//!
//! The main loop processes 16 floats per iteration into four independent
//! accumulators. Independent accumulators hide the latency of the fused
//! multiply-add, which would otherwise serialize on one register.

use core::arch::aarch64::{
    float32x4_t, vaddq_f32, vaddvq_f32, vdupq_n_f32, vfmaq_f32, vld1q_f32, vsubq_f32,
};

use super::{Backend, Kernels, kernel_table};
use crate::distance::scalar;

/// `f32` lanes in one 128-bit NEON register.
const LANES: usize = 4;
/// Floats consumed per iteration of the unrolled loop.
const BLOCK: usize = LANES * 4;

pub(super) fn kernels() -> Kernels {
    kernel_table!(Backend::Neon, dot, l2_squared)
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "dimension mismatch");
    let n = a.len();
    let (pa, pb) = (a.as_ptr(), b.as_ptr());
    let mut i = 0;

    // SAFETY: NEON is enabled for this target (see module docs). Every load
    // reads LANES floats starting at offset `i + k` where the loop condition
    // guarantees `i + k + LANES <= n`, and both slices have length `n`.
    // `vld1q_f32` has no alignment requirement beyond that of `f32`.
    let simd_sum = unsafe {
        let mut acc: [float32x4_t; 4] = [vdupq_n_f32(0.0); 4];
        while i + BLOCK <= n {
            for (k, acc) in acc.iter_mut().enumerate() {
                let off = i + k * LANES;
                *acc = vfmaq_f32(*acc, vld1q_f32(pa.add(off)), vld1q_f32(pb.add(off)));
            }
            i += BLOCK;
        }
        while i + LANES <= n {
            acc[0] = vfmaq_f32(acc[0], vld1q_f32(pa.add(i)), vld1q_f32(pb.add(i)));
            i += LANES;
        }
        horizontal_sum(acc)
    };

    simd_sum + scalar::dot(&a[i..], &b[i..])
}

fn l2_squared(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "dimension mismatch");
    let n = a.len();
    let (pa, pb) = (a.as_ptr(), b.as_ptr());
    let mut i = 0;

    // SAFETY: same bounds argument as `dot`: every load covers
    // `[i + k, i + k + LANES)` with `i + k + LANES <= n`.
    let simd_sum = unsafe {
        let mut acc: [float32x4_t; 4] = [vdupq_n_f32(0.0); 4];
        while i + BLOCK <= n {
            for (k, acc) in acc.iter_mut().enumerate() {
                let off = i + k * LANES;
                let d = vsubq_f32(vld1q_f32(pa.add(off)), vld1q_f32(pb.add(off)));
                *acc = vfmaq_f32(*acc, d, d);
            }
            i += BLOCK;
        }
        while i + LANES <= n {
            let d = vsubq_f32(vld1q_f32(pa.add(i)), vld1q_f32(pb.add(i)));
            acc[0] = vfmaq_f32(acc[0], d, d);
            i += LANES;
        }
        horizontal_sum(acc)
    };

    simd_sum + scalar::l2_squared(&a[i..], &b[i..])
}

/// Sum all lanes of all four accumulators.
#[inline(always)]
fn horizontal_sum(acc: [float32x4_t; 4]) -> f32 {
    // SAFETY: NEON is enabled for this target (see module docs); these
    // intrinsics only operate on registers.
    unsafe {
        let pair = vaddq_f32(vaddq_f32(acc[0], acc[1]), vaddq_f32(acc[2], acc[3]));
        vaddvq_f32(pair)
    }
}
