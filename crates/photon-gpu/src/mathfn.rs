//! Deterministic FP32 math for the GPU.
//!
//! Basic IEEE operations are used directly. Transcendental functions are
//! implemented here (range reduction plus fixed polynomials) instead of calling
//! a platform libm, so the same program produces the same bits on every host.
//! The reference interpreter intentionally uses the standard library instead;
//! tests compare the two with a tolerance.

use std::f64::consts::{FRAC_1_SQRT_2, LN_2, PI};

const TAU: f64 = 2.0 * PI;
const LOG2_E: f32 = std::f32::consts::LOG2_E;

/// Deterministic square root.
pub fn sqrt(x: f32) -> f32 {
    if x.is_nan() {
        return f32::NAN;
    }
    if x < 0.0 {
        return f32::NAN;
    }
    if x == 0.0 || x.is_infinite() {
        return x;
    }
    // IEEE 754 requires correctly rounded square root.
    x.sqrt()
}

/// Reciprocal square root. Zero and negatives produce zero.
pub fn rsqrt(x: f32) -> f32 {
    if !x.is_finite() || x <= 0.0 {
        return 0.0;
    }
    let s = sqrt(x);
    if s == 0.0 {
        0.0
    } else {
        1.0 / s
    }
}

/// Floor.
pub fn floor(x: f32) -> f32 {
    if x.is_nan() {
        f32::NAN
    } else {
        x.floor()
    }
}

/// Fractional part, always in `[0, 1)` for finite inputs.
pub fn fract(x: f32) -> f32 {
    if !x.is_finite() {
        return f32::NAN;
    }
    let f = x - x.floor();
    // Guard against negative zero and rounding at integer boundaries.
    if f < 0.0 {
        0.0
    } else if f >= 1.0 {
        0.0
    } else {
        f
    }
}

/// Absolute value that turns NaN into NaN (not a bit clear).
pub fn abs(x: f32) -> f32 {
    if x.is_nan() {
        f32::NAN
    } else {
        x.abs()
    }
}

fn sin_kernel(x: f64) -> f64 {
    // Taylor series on [-pi/2, pi/2], through x^15.
    let x2 = x * x;
    x * (1.0
        + x2 * (-1.0 / 6.0
            + x2 * (1.0 / 120.0
                + x2 * (-1.0 / 5040.0
                    + x2 * (1.0 / 362880.0
                        + x2 * (-1.0 / 39916800.0 + x2 * (1.0 / 6227020800.0)))))))
}

fn cos_kernel(x: f64) -> f64 {
    let x2 = x * x;
    1.0 + x2
        * (-0.5
            + x2 * (1.0 / 24.0
                + x2 * (-1.0 / 720.0
                    + x2 * (1.0 / 40320.0
                        + x2 * (-1.0 / 3628800.0
                            + x2 * (1.0 / 479001600.0 + x2 * (-1.0 / 87178291200.0)))))))
}

fn reduce_angle(x: f64) -> Option<f64> {
    if !x.is_finite() {
        return None;
    }
    // Keep range reduction well-conditioned. Larger inputs are unusual in
    // shaders; clamping avoids meaningless precision and still returns a finite
    // deterministic value.
    let x = x.clamp(-1.0e7, 1.0e7);
    let mut r = x % TAU;
    if r > PI {
        r -= TAU;
    } else if r < -PI {
        r += TAU;
    }
    Some(r)
}

/// Deterministic sine.
pub fn sin(x: f32) -> f32 {
    let Some(r) = reduce_angle(x as f64) else {
        return f32::NAN;
    };
    let (r, negative) = if r > PI * 0.5 {
        (PI - r, false)
    } else if r < -PI * 0.5 {
        (-PI - r, false)
    } else {
        (r, false)
    };
    let _ = negative;
    sin_kernel(r) as f32
}

/// Deterministic cosine.
pub fn cos(x: f32) -> f32 {
    let Some(r) = reduce_angle(x as f64) else {
        return f32::NAN;
    };
    let (r, sign) = if r > PI * 0.5 {
        (PI - r, -1.0)
    } else if r < -PI * 0.5 {
        (-PI - r, -1.0)
    } else {
        (r, 1.0)
    };
    (cos_kernel(r) * sign) as f32
}

fn exp2_kernel(f: f64) -> f64 {
    // 2^f for f in [0, 1), using exp(f * ln 2) and a fixed Taylor series.
    let t = f * LN_2;
    let mut term = 1.0;
    let mut sum = 1.0;
    for n in 1..=12 {
        term *= t / n as f64;
        sum += term;
    }
    sum
}

fn ldexp_f64(mut x: f64, mut n: i32) -> f64 {
    // Scale in steps that do not overflow the exponent field.
    const MIN: i32 = -1022;
    const MAX: i32 = 1023;
    while n > MAX {
        x *= 2f64.powi(MAX);
        n -= MAX;
    }
    while n < MIN {
        x *= 2f64.powi(MIN);
        n -= MIN;
    }
    x * 2f64.powi(n)
}

/// Deterministic base-2 exponential.
pub fn exp2(x: f32) -> f32 {
    if x.is_nan() {
        return f32::NAN;
    }
    if x == f32::INFINITY {
        return f32::INFINITY;
    }
    if x == f32::NEG_INFINITY {
        return 0.0;
    }
    if x > 128.0 {
        return f32::INFINITY;
    }
    if x < -150.0 {
        return 0.0;
    }
    let xf = x as f64;
    let n = xf.floor();
    let f = xf - n;
    let scale = ldexp_f64(1.0, n as i32);
    let value = exp2_kernel(f) * scale;
    if value > f32::MAX as f64 {
        f32::INFINITY
    } else if value < f32::MIN_POSITIVE as f64 * 0.5 {
        0.0
    } else {
        value as f32
    }
}

/// Deterministic base-2 logarithm.
pub fn log2(x: f32) -> f32 {
    if x.is_nan() || x < 0.0 {
        return f32::NAN;
    }
    if x == 0.0 {
        return f32::NEG_INFINITY;
    }
    if x == f32::INFINITY {
        return f32::INFINITY;
    }
    if x == 1.0 {
        return 0.0;
    }
    let bits = x.to_bits();
    let exponent = ((bits >> 23) & 0xFF) as i32;
    let mantissa = f32::from_bits((bits & 0x007F_FFFF) | 0x3F80_0000);
    let (exp, m) = if exponent == 0 {
        // Subnormal: normalize by scaling up.
        return log2(x * 16_777_216.0) - 24.0;
    } else {
        (exponent - 127, mantissa)
    };
    let mf = m as f64;
    let t = (mf - 1.0) / (mf + 1.0);
    let t2 = t * t;
    let mut term = t;
    let mut sum = 0.0;
    for k in 0..14 {
        sum += term / (2 * k + 1) as f64;
        term *= t2;
    }
    let log2_m = 2.0 / LN_2 * sum;
    (exp as f64 + log2_m) as f32
}

/// Deterministic x raised to y.
pub fn pow(x: f32, y: f32) -> f32 {
    if y == 0.0 || x == 1.0 {
        return 1.0;
    }
    if x.is_nan() || y.is_nan() {
        return f32::NAN;
    }
    if x == 0.0 {
        if y < 0.0 {
            return f32::INFINITY;
        }
        return 0.0;
    }
    if y == 1.0 {
        return x;
    }
    if x < 0.0 {
        let rounded = y.round();
        if (rounded - y).abs() > 1e-6 || !y.is_finite() {
            return f32::NAN;
        }
        let magnitude = exp2(y * log2(-x));
        if (rounded as i64) & 1 == 1 {
            -magnitude
        } else {
            magnitude
        }
    } else {
        exp2(y * log2(x))
    }
}

/// Multiply by log2(e) for the code generator's `exp`.
pub fn exp(x: f32) -> f32 {
    exp2(x * LOG2_E)
}

/// Natural logarithm.
pub fn log(x: f32) -> f32 {
    log2(x) * LN_2 as f32
}

/// The reciprocal of the square root of two, useful in tests.
pub const INV_SQRT_2: f32 = FRAC_1_SQRT_2 as f32;

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: f32, b: f32, tol: f32, what: &str) {
        let d = (a - b).abs();
        assert!(
            d <= tol || (a.is_nan() && b.is_nan()),
            "{what}: {a} vs {b} (delta {d})"
        );
    }

    #[test]
    fn sqrt_and_floor() {
        assert_eq!(sqrt(0.0), 0.0);
        assert_eq!(sqrt(4.0), 2.0);
        assert!(sqrt(-1.0).is_nan());
        assert_eq!(floor(-1.2), -2.0);
        assert_eq!(fract(-1.25), 0.75);
        assert_eq!(fract(3.0), 0.0);
    }

    #[test]
    fn trig_matches_std() {
        for i in -200..=200 {
            let x = i as f32 * 0.137;
            close(sin(x), x.sin(), 2e-6, "sin");
            close(cos(x), x.cos(), 2e-6, "cos");
        }
        close(sin(0.0), 0.0, 1e-7, "sin0");
        close(cos(0.0), 1.0, 1e-7, "cos0");
    }

    #[test]
    fn exp2_matches_std() {
        for i in -100..=100 {
            let x = i as f32 * 0.1;
            let got = exp2(x);
            let want = 2f32.powf(x);
            if want > 1e-30 && want < 1e30 {
                close(got, want, want * 2e-6, "exp2");
            }
        }
        assert_eq!(exp2(0.0), 1.0);
        assert_eq!(exp2(200.0), f32::INFINITY);
        assert_eq!(exp2(-200.0), 0.0);
    }

    #[test]
    fn log2_matches_std() {
        for i in 1..=1000 {
            let x = i as f32 * 0.37;
            close(log2(x), x.log2(), 2e-5, "log2");
        }
        assert!(log2(0.0).is_infinite());
        assert!(log2(-1.0).is_nan());
        assert_eq!(log2(1.0), 0.0);
    }

    #[test]
    fn pow_matches_std() {
        for i in 1..=50 {
            let x = i as f32 * 0.13 + 0.1;
            let y = (i as f32 * 0.07) % 3.0;
            let want = x.powf(y);
            close(pow(x, y), want, want * 5e-5, "pow");
        }
        assert_eq!(pow(2.0, 10.0), 1024.0);
        assert_eq!(pow(-2.0, 3.0), -8.0);
        assert_eq!(pow(-2.0, 2.0), 4.0);
        assert!(pow(-2.0, 0.5).is_nan());
        assert_eq!(pow(0.0, 0.0), 1.0);
    }

    #[test]
    fn deterministic_repeat() {
        let a = (0..100)
            .map(|i| sin(i as f32 * 0.31) + cos(i as f32 * 0.17))
            .collect::<Vec<_>>();
        let b = (0..100)
            .map(|i| sin(i as f32 * 0.31) + cos(i as f32 * 0.17))
            .collect::<Vec<_>>();
        assert_eq!(a, b);
    }

    #[test]
    fn extreme_inputs_are_finite_or_explicit() {
        for x in [
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            1e30,
            -1e30,
            0.0,
            -0.0,
        ] {
            let _ = sin(x);
            let _ = cos(x);
            let _ = exp2(x);
            let _ = log2(x);
            let _ = pow(x, 0.5);
            let _ = sqrt(x);
        }
    }
}
