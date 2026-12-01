//! Deterministic scalar, vector and matrix math used across Photon.
//!
//! Matrices are column-major, matching the shader language's `mat*vec`
//! convention. All values are `f32`; no external crates are used.

use std::ops::{Add, AddAssign, Div, DivAssign, Index, IndexMut, Mul, MulAssign, Neg, Sub, SubAssign};

/// A 2-component vector.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Vec2 {
    pub x: f32,
    pub y: f32,
}

/// A 3-component vector.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Vec3 {
    pub x: f32,
    pub y: f32,
    pub z: f32,
}

/// A 4-component vector.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Vec4 {
    pub x: f32,
    pub y: f32,
    pub z: f32,
    pub w: f32,
}

impl Vec2 {
    pub const ZERO: Self = Self { x: 0.0, y: 0.0 };
    pub const ONE: Self = Self { x: 1.0, y: 1.0 };

    /// Construct from components.
    pub const fn new(x: f32, y: f32) -> Self {
        Self { x, y }
    }
    /// Construct from an array.
    pub const fn from_array(a: [f32; 2]) -> Self {
        Self { x: a[0], y: a[1] }
    }
    /// Convert to an array.
    pub const fn to_array(self) -> [f32; 2] {
        [self.x, self.y]
    }
    /// Splat a scalar.
    pub const fn splat(v: f32) -> Self {
        Self { x: v, y: v }
    }
    /// Dot product.
    pub fn dot(self, o: Self) -> f32 {
        self.x * o.x + self.y * o.y
    }
    /// Squared length.
    pub fn length_squared(self) -> f32 {
        self.dot(self)
    }
    /// Euclidean length.
    pub fn length(self) -> f32 {
        self.length_squared().sqrt()
    }
    /// Normalized vector, or zero for a zero-length input.
    pub fn normalize(self) -> Self {
        let len = self.length();
        if len > 0.0 && len.is_finite() {
            self / len
        } else {
            Self::ZERO
        }
    }
    /// Component-wise minimum.
    pub fn min(self, o: Self) -> Self {
        Self::new(self.x.min(o.x), self.y.min(o.y))
    }
    /// Component-wise maximum.
    pub fn max(self, o: Self) -> Self {
        Self::new(self.x.max(o.x), self.y.max(o.y))
    }
    /// Linear interpolation.
    pub fn lerp(self, o: Self, t: f32) -> Self {
        self + (o - self) * t
    }
    /// Convert to 3D with `z`.
    pub const fn extend(self, z: f32) -> Vec3 {
        Vec3::new(self.x, self.y, z)
    }
    /// Convert to homogeneous coordinates.
    pub const fn vec4(self, z: f32, w: f32) -> Vec4 {
        Vec4::new(self.x, self.y, z, w)
    }
}

impl Vec3 {
    pub const ZERO: Self = Self { x: 0.0, y: 0.0, z: 0.0 };
    pub const ONE: Self = Self { x: 1.0, y: 1.0, z: 1.0 };
    pub const X: Self = Self { x: 1.0, y: 0.0, z: 0.0 };
    pub const Y: Self = Self { x: 0.0, y: 1.0, z: 0.0 };
    pub const Z: Self = Self { x: 0.0, y: 0.0, z: 1.0 };

    /// Construct from components.
    pub const fn new(x: f32, y: f32, z: f32) -> Self {
        Self { x, y, z }
    }
    /// Construct from an array.
    pub const fn from_array(a: [f32; 3]) -> Self {
        Self { x: a[0], y: a[1], z: a[2] }
    }
    /// Convert to an array.
    pub const fn to_array(self) -> [f32; 3] {
        [self.x, self.y, self.z]
    }
    /// Splat a scalar.
    pub const fn splat(v: f32) -> Self {
        Self { x: v, y: v, z: v }
    }
    /// Dot product.
    pub fn dot(self, o: Self) -> f32 {
        self.x * o.x + self.y * o.y + self.z * o.z
    }
    /// Cross product.
    pub fn cross(self, o: Self) -> Self {
        Self::new(
            self.y * o.z - self.z * o.y,
            self.z * o.x - self.x * o.z,
            self.x * o.y - self.y * o.x,
        )
    }
    /// Squared length.
    pub fn length_squared(self) -> f32 {
        self.dot(self)
    }
    /// Euclidean length.
    pub fn length(self) -> f32 {
        self.length_squared().sqrt()
    }
    /// Normalized vector, or zero for a zero-length input.
    pub fn normalize(self) -> Self {
        let len = self.length();
        if len > 0.0 && len.is_finite() {
            self / len
        } else {
            Self::ZERO
        }
    }
    /// Component-wise minimum.
    pub fn min(self, o: Self) -> Self {
        Self::new(self.x.min(o.x), self.y.min(o.y), self.z.min(o.z))
    }
    /// Component-wise maximum.
    pub fn max(self, o: Self) -> Self {
        Self::new(self.x.max(o.x), self.y.max(o.y), self.z.max(o.z))
    }
    /// Component-wise absolute value.
    pub fn abs(self) -> Self {
        Self::new(self.x.abs(), self.y.abs(), self.z.abs())
    }
    /// Linear interpolation.
    pub fn lerp(self, o: Self, t: f32) -> Self {
        self + (o - self) * t
    }
    /// Drop the z component.
    pub const fn xy(self) -> Vec2 {
        Vec2::new(self.x, self.y)
    }
    /// Convert to 4D with `w`.
    pub const fn extend(self, w: f32) -> Vec4 {
        Vec4::new(self.x, self.y, self.z, w)
    }
    /// Reflect around a normalized normal.
    pub fn reflect(self, n: Self) -> Self {
        self - n * (2.0 * self.dot(n))
    }
}

impl Vec4 {
    pub const ZERO: Self = Self { x: 0.0, y: 0.0, z: 0.0, w: 0.0 };
    pub const ONE: Self = Self { x: 1.0, y: 1.0, z: 1.0, w: 1.0 };

    /// Construct from components.
    pub const fn new(x: f32, y: f32, z: f32, w: f32) -> Self {
        Self { x, y, z, w }
    }
    /// Construct from an array.
    pub const fn from_array(a: [f32; 4]) -> Self {
        Self { x: a[0], y: a[1], z: a[2], w: a[3] }
    }
    /// Convert to an array.
    pub const fn to_array(self) -> [f32; 4] {
        [self.x, self.y, self.z, self.w]
    }
    /// Splat a scalar.
    pub const fn splat(v: f32) -> Self {
        Self { x: v, y: v, z: v, w: v }
    }
    /// Dot product.
    pub fn dot(self, o: Self) -> f32 {
        self.x * o.x + self.y * o.y + self.z * o.z + self.w * o.w
    }
    /// Squared length.
    pub fn length_squared(self) -> f32 {
        self.dot(self)
    }
    /// Euclidean length.
    pub fn length(self) -> f32 {
        self.length_squared().sqrt()
    }
    /// Normalized vector, or zero for a zero-length input.
    pub fn normalize(self) -> Self {
        let len = self.length();
        if len > 0.0 && len.is_finite() {
            self / len
        } else {
            Self::ZERO
        }
    }
    /// Component-wise minimum.
    pub fn min(self, o: Self) -> Self {
        Self::new(self.x.min(o.x), self.y.min(o.y), self.z.min(o.z), self.w.min(o.w))
    }
    /// Component-wise maximum.
    pub fn max(self, o: Self) -> Self {
        Self::new(self.x.max(o.x), self.y.max(o.y), self.z.max(o.z), self.w.max(o.w))
    }
    /// Component-wise absolute value.
    pub fn abs(self) -> Self {
        Self::new(self.x.abs(), self.y.abs(), self.z.abs(), self.w.abs())
    }
    /// Linear interpolation.
    pub fn lerp(self, o: Self, t: f32) -> Self {
        self + (o - self) * t
    }
    /// Drop w.
    pub const fn xyz(self) -> Vec3 {
        Vec3::new(self.x, self.y, self.z)
    }
    /// Drop z and w.
    pub const fn xy(self) -> Vec2 {
        Vec2::new(self.x, self.y)
    }
    /// Convert to 3D by dividing by w, guarding a zero w.
    pub fn perspective_divide(self) -> Vec3 {
        if self.w.abs() > f32::EPSILON && self.w.is_finite() {
            Vec3::new(self.x / self.w, self.y / self.w, self.z / self.w)
        } else {
            Vec3::new(self.x, self.y, self.z)
        }
    }
}

macro_rules! vec_ops2 {
    ($t:ty, $n:expr) => {
        impl Add for $t {
            type Output = Self;
            fn add(self, o: Self) -> Self {
                Self::from_array(std::array::from_fn(|i| self[i] + o[i]))
            }
        }
        impl Sub for $t {
            type Output = Self;
            fn sub(self, o: Self) -> Self {
                Self::from_array(std::array::from_fn(|i| self[i] - o[i]))
            }
        }
        impl Mul for $t {
            type Output = Self;
            fn mul(self, o: Self) -> Self {
                Self::from_array(std::array::from_fn(|i| self[i] * o[i]))
            }
        }
        impl Div for $t {
            type Output = Self;
            fn div(self, o: Self) -> Self {
                Self::from_array(std::array::from_fn(|i| self[i] / o[i]))
            }
        }
        impl Mul<f32> for $t {
            type Output = Self;
            fn mul(self, s: f32) -> Self {
                Self::from_array(std::array::from_fn(|i| self[i] * s))
            }
        }
        impl Div<f32> for $t {
            type Output = Self;
            fn div(self, s: f32) -> Self {
                Self::from_array(std::array::from_fn(|i| self[i] / s))
            }
        }
        impl Neg for $t {
            type Output = Self;
            fn neg(self) -> Self {
                Self::from_array(std::array::from_fn(|i| -self[i]))
            }
        }
        impl AddAssign for $t {
            fn add_assign(&mut self, o: Self) {
                *self = *self + o;
            }
        }
        impl SubAssign for $t {
            fn sub_assign(&mut self, o: Self) {
                *self = *self - o;
            }
        }
        impl MulAssign for $t {
            fn mul_assign(&mut self, o: Self) {
                *self = *self * o;
            }
        }
        impl DivAssign for $t {
            fn div_assign(&mut self, o: Self) {
                *self = *self / o;
            }
        }
    };
}

vec_ops2!(Vec2, 2);
vec_ops2!(Vec3, 3);
vec_ops2!(Vec4, 4);

impl Index<usize> for Vec2 {
    type Output = f32;
    fn index(&self, i: usize) -> &f32 {
        match i {
            0 => &self.x,
            1 => &self.y,
            _ => panic!("Vec2 index {i} out of range"),
        }
    }
}
impl IndexMut<usize> for Vec2 {
    fn index_mut(&mut self, i: usize) -> &mut f32 {
        match i {
            0 => &mut self.x,
            1 => &mut self.y,
            _ => panic!("Vec2 index {i} out of range"),
        }
    }
}
impl Index<usize> for Vec3 {
    type Output = f32;
    fn index(&self, i: usize) -> &f32 {
        match i {
            0 => &self.x,
            1 => &self.y,
            2 => &self.z,
            _ => panic!("Vec3 index {i} out of range"),
        }
    }
}
impl IndexMut<usize> for Vec3 {
    fn index_mut(&mut self, i: usize) -> &mut f32 {
        match i {
            0 => &mut self.x,
            1 => &mut self.y,
            2 => &mut self.z,
            _ => panic!("Vec3 index {i} out of range"),
        }
    }
}
impl Index<usize> for Vec4 {
    type Output = f32;
    fn index(&self, i: usize) -> &f32 {
        match i {
            0 => &self.x,
            1 => &self.y,
            2 => &self.z,
            3 => &self.w,
            _ => panic!("Vec4 index {i} out of range"),
        }
    }
}
impl IndexMut<usize> for Vec4 {
    fn index_mut(&mut self, i: usize) -> &mut f32 {
        match i {
            0 => &mut self.x,
            1 => &mut self.y,
            2 => &mut self.z,
            3 => &mut self.w,
            _ => panic!("Vec4 index {i} out of range"),
        }
    }
}

impl From<[f32; 2]> for Vec2 {
    fn from(v: [f32; 2]) -> Self {
        Self::from_array(v)
    }
}
impl From<[f32; 3]> for Vec3 {
    fn from(v: [f32; 3]) -> Self {
        Self::from_array(v)
    }
}
impl From<[f32; 4]> for Vec4 {
    fn from(v: [f32; 4]) -> Self {
        Self::from_array(v)
    }
}
impl From<Vec2> for [f32; 2] {
    fn from(v: Vec2) -> Self {
        v.to_array()
    }
}
impl From<Vec3> for [f32; 3] {
    fn from(v: Vec3) -> Self {
        v.to_array()
    }
}
impl From<Vec4> for [f32; 4] {
    fn from(v: Vec4) -> Self {
        v.to_array()
    }
}

/// A 2x2 matrix, column-major.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Mat2 {
    pub cols: [Vec2; 2],
}

/// A 3x3 matrix, column-major.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Mat3 {
    pub cols: [Vec3; 3],
}

/// A 4x4 matrix, column-major.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Mat4 {
    pub cols: [Vec4; 4],
}

impl Default for Mat2 {
    fn default() -> Self {
        Self::IDENTITY
    }
}
impl Default for Mat3 {
    fn default() -> Self {
        Self::IDENTITY
    }
}
impl Default for Mat4 {
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl Mat2 {
    pub const IDENTITY: Self = Self {
        cols: [Vec2::new(1.0, 0.0), Vec2::new(0.0, 1.0)],
    };

    /// Construct from columns.
    pub const fn from_cols(c0: Vec2, c1: Vec2) -> Self {
        Self { cols: [c0, c1] }
    }
    /// Construct from a row-major array.
    pub const fn from_rows(r: [[f32; 2]; 2]) -> Self {
        Self::from_cols(Vec2::new(r[0][0], r[1][0]), Vec2::new(r[0][1], r[1][1]))
    }
    /// Convert to a row-major array.
    pub fn to_rows(self) -> [[f32; 2]; 2] {
        [
            [self.cols[0].x, self.cols[1].x],
            [self.cols[0].y, self.cols[1].y],
        ]
    }
    /// Transpose.
    pub fn transpose(self) -> Self {
        Self::from_rows(self.to_rows())
    }
    /// Multiply by a column vector.
    pub fn mul_vec2(self, v: Vec2) -> Vec2 {
        self.cols[0] * v.x + self.cols[1] * v.y
    }
    /// Matrix product.
    pub fn mul_mat2(self, o: Self) -> Self {
        Self::from_cols(self.mul_vec2(o.cols[0]), self.mul_vec2(o.cols[1]))
    }
    /// Determinant.
    pub fn determinant(self) -> f32 {
        self.cols[0].x * self.cols[1].y - self.cols[1].x * self.cols[0].y
    }
    /// Inverse, or identity when singular.
    pub fn inverse(self) -> Self {
        let det = self.determinant();
        if det.abs() < 1e-12 || !det.is_finite() {
            return Self::IDENTITY;
        }
        let inv = 1.0 / det;
        Self::from_cols(
            Vec2::new(self.cols[1].y * inv, -self.cols[0].y * inv),
            Vec2::new(-self.cols[1].x * inv, self.cols[0].x * inv),
        )
    }
}

impl Mat3 {
    pub const IDENTITY: Self = Self {
        cols: [
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
            Vec3::new(0.0, 0.0, 1.0),
        ],
    };

    /// Construct from columns.
    pub const fn from_cols(c0: Vec3, c1: Vec3, c2: Vec3) -> Self {
        Self { cols: [c0, c1, c2] }
    }
    /// Construct from a row-major array.
    pub const fn from_rows(r: [[f32; 3]; 3]) -> Self {
        Self::from_cols(
            Vec3::new(r[0][0], r[1][0], r[2][0]),
            Vec3::new(r[0][1], r[1][1], r[2][1]),
            Vec3::new(r[0][2], r[1][2], r[2][2]),
        )
    }
    /// Convert to a row-major array.
    pub fn to_rows(self) -> [[f32; 3]; 3] {
        [
            [self.cols[0].x, self.cols[1].x, self.cols[2].x],
            [self.cols[0].y, self.cols[1].y, self.cols[2].y],
            [self.cols[0].z, self.cols[1].z, self.cols[2].z],
        ]
    }
    /// Transpose.
    pub fn transpose(self) -> Self {
        Self::from_rows(self.to_rows())
    }
    /// Multiply by a column vector.
    pub fn mul_vec3(self, v: Vec3) -> Vec3 {
        self.cols[0] * v.x + self.cols[1] * v.y + self.cols[2] * v.z
    }
    /// Matrix product.
    pub fn mul_mat3(self, o: Self) -> Self {
        Self::from_cols(
            self.mul_vec3(o.cols[0]),
            self.mul_vec3(o.cols[1]),
            self.mul_vec3(o.cols[2]),
        )
    }
    /// Determinant.
    pub fn determinant(self) -> f32 {
        self.cols[0].dot(self.cols[1].cross(self.cols[2]))
    }
    /// Inverse, or identity when singular.
    pub fn inverse(self) -> Self {
        let det = self.determinant();
        if det.abs() < 1e-12 || !det.is_finite() {
            return Self::IDENTITY;
        }
        let mut a = [[0.0f64; 6]; 3];
        for r in 0..3 {
            for c in 0..3 {
                a[r][c] = self.cols[c][r] as f64;
            }
            a[r][3 + r] = 1.0;
        }
        for col in 0..3 {
            let mut pivot = col;
            for r in (col + 1)..3 {
                if a[r][col].abs() > a[pivot][col].abs() {
                    pivot = r;
                }
            }
            if a[pivot][col].abs() < 1e-12 || !a[pivot][col].is_finite() {
                return Self::IDENTITY;
            }
            if pivot != col {
                a.swap(pivot, col);
            }
            let inv_pivot = 1.0 / a[col][col];
            for c in 0..6 {
                a[col][c] *= inv_pivot;
            }
            for r in 0..3 {
                if r != col {
                    let factor = a[r][col];
                    if factor != 0.0 {
                        for c in 0..6 {
                            a[r][c] -= factor * a[col][c];
                        }
                    }
                }
            }
        }
        let mut out = Self::IDENTITY;
        for r in 0..3 {
            for c in 0..3 {
                out.cols[c][r] = a[r][3 + c] as f32;
            }
        }
        out
    }
}

impl Mat4 {
    pub const IDENTITY: Self = Self {
        cols: [
            Vec4::new(1.0, 0.0, 0.0, 0.0),
            Vec4::new(0.0, 1.0, 0.0, 0.0),
            Vec4::new(0.0, 0.0, 1.0, 0.0),
            Vec4::new(0.0, 0.0, 0.0, 1.0),
        ],
    };

    /// Construct from columns.
    pub const fn from_cols(c0: Vec4, c1: Vec4, c2: Vec4, c3: Vec4) -> Self {
        Self { cols: [c0, c1, c2, c3] }
    }
    /// Construct from a row-major array.
    pub const fn from_rows(r: [[f32; 4]; 4]) -> Self {
        Self::from_cols(
            Vec4::new(r[0][0], r[1][0], r[2][0], r[3][0]),
            Vec4::new(r[0][1], r[1][1], r[2][1], r[3][1]),
            Vec4::new(r[0][2], r[1][2], r[2][2], r[3][2]),
            Vec4::new(r[0][3], r[1][3], r[2][3], r[3][3]),
        )
    }
    /// Convert to a row-major array.
    pub fn to_rows(self) -> [[f32; 4]; 4] {
        [
            [self.cols[0].x, self.cols[1].x, self.cols[2].x, self.cols[3].x],
            [self.cols[0].y, self.cols[1].y, self.cols[2].y, self.cols[3].y],
            [self.cols[0].z, self.cols[1].z, self.cols[2].z, self.cols[3].z],
            [self.cols[0].w, self.cols[1].w, self.cols[2].w, self.cols[3].w],
        ]
    }
    /// Transpose.
    pub fn transpose(self) -> Self {
        Self::from_rows(self.to_rows())
    }
    /// Multiply by a column vector.
    pub fn mul_vec4(self, v: Vec4) -> Vec4 {
        self.cols[0] * v.x + self.cols[1] * v.y + self.cols[2] * v.z + self.cols[3] * v.w
    }
    /// Matrix product.
    pub fn mul_mat4(self, o: Self) -> Self {
        Self::from_cols(
            self.mul_vec4(o.cols[0]),
            self.mul_vec4(o.cols[1]),
            self.mul_vec4(o.cols[2]),
            self.mul_vec4(o.cols[3]),
        )
    }
    /// The upper-left 3x3 block.
    pub fn mat3(self) -> Mat3 {
        Mat3::from_cols(self.cols[0].xyz(), self.cols[1].xyz(), self.cols[2].xyz())
    }
    /// Determinant.
    pub fn determinant(self) -> f32 {
        let m = self.to_rows();
        let a = m[0][0];
        let b = m[0][1];
        let c = m[0][2];
        let d = m[0][3];
        let e = m[1][0];
        let f = m[1][1];
        let g = m[1][2];
        let h = m[1][3];
        let i = m[2][0];
        let j = m[2][1];
        let k = m[2][2];
        let l = m[2][3];
        let mm = m[3][0];
        let n = m[3][1];
        let o = m[3][2];
        let p = m[3][3];
        a * (f * (k * p - l * o) - g * (j * p - l * n) + h * (j * o - k * n))
            - b * (e * (k * p - l * o) - g * (i * p - l * mm) + h * (i * o - k * mm))
            + c * (e * (j * p - l * n) - f * (i * p - l * mm) + h * (i * n - j * mm))
            - d * (e * (j * o - k * n) - f * (i * o - k * mm) + g * (i * n - j * mm))
    }

    /// Inverse, or identity when singular.
    pub fn inverse(self) -> Self {
        // Gauss-Jordan in f64, with partial pivoting. Using one well-tested
        // formulation keeps view/projection math correct without magic signs.
        let mut a = [[0.0f64; 8]; 4];
        for r in 0..4 {
            for c in 0..4 {
                a[r][c] = self.cols[c][r] as f64;
            }
            a[r][4 + r] = 1.0;
        }
        for col in 0..4 {
            let mut pivot = col;
            for r in (col + 1)..4 {
                if a[r][col].abs() > a[pivot][col].abs() {
                    pivot = r;
                }
            }
            if a[pivot][col].abs() < 1e-12 || !a[pivot][col].is_finite() {
                return Self::IDENTITY;
            }
            if pivot != col {
                a.swap(pivot, col);
            }
            let inv_pivot = 1.0 / a[col][col];
            for c in 0..8 {
                a[col][c] *= inv_pivot;
            }
            for r in 0..4 {
                if r != col {
                    let factor = a[r][col];
                    if factor != 0.0 {
                        for c in 0..8 {
                            a[r][c] -= factor * a[col][c];
                        }
                    }
                }
            }
        }
        let mut out = Self::IDENTITY;
        for r in 0..4 {
            for c in 0..4 {
                out.cols[c][r] = a[r][4 + c] as f32;
            }
        }
        out
    }

    /// Translation matrix.
    pub fn translation(t: Vec3) -> Self {
        let mut m = Self::IDENTITY;
        m.cols[3] = Vec4::new(t.x, t.y, t.z, 1.0);
        m
    }
    /// Scale matrix.
    pub fn scale(s: Vec3) -> Self {
        let mut m = Self::IDENTITY;
        m.cols[0].x = s.x;
        m.cols[1].y = s.y;
        m.cols[2].z = s.z;
        m
    }
    /// Rotation around the X axis, radians.
    pub fn rotation_x(angle: f32) -> Self {
        let (s, c) = angle.sin_cos();
        Self::from_rows([
            [1.0, 0.0, 0.0, 0.0],
            [0.0, c, -s, 0.0],
            [0.0, s, c, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ])
    }
    /// Rotation around the Y axis, radians.
    pub fn rotation_y(angle: f32) -> Self {
        let (s, c) = angle.sin_cos();
        Self::from_rows([
            [c, 0.0, s, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [-s, 0.0, c, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ])
    }
    /// Rotation around the Z axis, radians.
    pub fn rotation_z(angle: f32) -> Self {
        let (s, c) = angle.sin_cos();
        Self::from_rows([
            [c, -s, 0.0, 0.0],
            [s, c, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ])
    }
    /// Composition of translation, rotation (Y * X * Z) and scale.
    pub fn trs(t: Vec3, rotation: Vec3, s: Vec3) -> Self {
        Self::translation(t)
            * Self::rotation_y(rotation.y)
            * Self::rotation_x(rotation.x)
            * Self::rotation_z(rotation.z)
            * Self::scale(s)
    }
    /// Right-handed look-at view matrix.
    pub fn look_at(eye: Vec3, center: Vec3, up: Vec3) -> Self {
        let f = (center - eye).normalize();
        let s = f.cross(up).normalize();
        let u = s.cross(f);
        Self::from_cols(
            Vec4::new(s.x, u.x, -f.x, 0.0),
            Vec4::new(s.y, u.y, -f.y, 0.0),
            Vec4::new(s.z, u.z, -f.z, 0.0),
            Vec4::new(-s.dot(eye), -u.dot(eye), f.dot(eye), 1.0),
        )
    }
    /// OpenGL-style perspective projection. Clip z is in `[-w, w]`.
    pub fn perspective(fovy_radians: f32, aspect: f32, near: f32, far: f32) -> Self {
        let f = 1.0 / (fovy_radians * 0.5).tan();
        let nf = 1.0 / (near - far);
        Self::from_rows([
            [f / aspect, 0.0, 0.0, 0.0],
            [0.0, f, 0.0, 0.0],
            [0.0, 0.0, (far + near) * nf, 2.0 * far * near * nf],
            [0.0, 0.0, -1.0, 0.0],
        ])
    }
    /// Orthographic projection. Clip z is in `[-w, w]`.
    pub fn orthographic(left: f32, right: f32, bottom: f32, top: f32, near: f32, far: f32) -> Self {
        let lr = 1.0 / (left - right);
        let bt = 1.0 / (bottom - top);
        let nf = 1.0 / (near - far);
        Self::from_rows([
            [-2.0 * lr, 0.0, 0.0, (left + right) * lr],
            [0.0, -2.0 * bt, 0.0, (top + bottom) * bt],
            [0.0, 0.0, 2.0 * nf, (far + near) * nf],
            [0.0, 0.0, 0.0, 1.0],
        ])
    }
}

impl Mul for Mat2 {
    type Output = Self;
    fn mul(self, o: Self) -> Self {
        self.mul_mat2(o)
    }
}
impl Mul for Mat3 {
    type Output = Self;
    fn mul(self, o: Self) -> Self {
        self.mul_mat3(o)
    }
}
impl Mul for Mat4 {
    type Output = Self;
    fn mul(self, o: Self) -> Self {
        self.mul_mat4(o)
    }
}
impl Mul<Vec2> for Mat2 {
    type Output = Vec2;
    fn mul(self, v: Vec2) -> Vec2 {
        self.mul_vec2(v)
    }
}
impl Mul<Vec3> for Mat3 {
    type Output = Vec3;
    fn mul(self, v: Vec3) -> Vec3 {
        self.mul_vec3(v)
    }
}
impl Mul<Vec4> for Mat4 {
    type Output = Vec4;
    fn mul(self, v: Vec4) -> Vec4 {
        self.mul_vec4(v)
    }
}
impl Mul<f32> for Mat4 {
    type Output = Self;
    fn mul(self, s: f32) -> Self {
        Self::from_cols(
            self.cols[0] * s,
            self.cols[1] * s,
            self.cols[2] * s,
            self.cols[3] * s,
        )
    }
}

/// Fill `[f32; 4]` with `v`.
pub fn rgba(v: Vec4) -> [f32; 4] {
    v.to_array()
}

/// Clamp a float to `[lo, hi]`, treating NaN as `lo`.
pub fn clamp(v: f32, lo: f32, hi: f32) -> f32 {
    if v.is_nan() {
        lo
    } else {
        v.max(lo).min(hi)
    }
}

/// Smooth Hermite interpolation between two edges.
pub fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    if (edge1 - edge0).abs() <= f32::EPSILON {
        return if x < edge0 { 0.0 } else { 1.0 };
    }
    let t = clamp((x - edge0) / (edge1 - edge0), 0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vec_arithmetic() {
        let a = Vec3::new(1.0, 2.0, 3.0);
        let b = Vec3::new(4.0, 5.0, 6.0);
        assert_eq!(a + b, Vec3::new(5.0, 7.0, 9.0));
        assert_eq!(a * 2.0, Vec3::new(2.0, 4.0, 6.0));
        assert_eq!(a.dot(b), 32.0);
        assert_eq!(a.cross(b), Vec3::new(-3.0, 6.0, -3.0));
        assert_eq!(a[1], 2.0);
        assert_eq!(a.xy(), Vec2::new(1.0, 2.0));
    }

    #[test]
    fn normalize_zero() {
        assert_eq!(Vec4::ZERO.normalize(), Vec4::ZERO);
        assert!((Vec3::new(3.0, 4.0, 0.0).normalize().length() - 1.0).abs() < 1e-6);
    }

    #[test]
    fn matrix_identity_and_vector() {
        let m = Mat4::IDENTITY;
        let v = Vec4::new(1.0, 2.0, 3.0, 1.0);
        assert_eq!(m * v, v);
        let t = Mat4::translation(Vec3::new(10.0, 20.0, 30.0));
        assert_eq!(t * v, Vec4::new(11.0, 22.0, 33.0, 1.0));
    }

    #[test]
    fn matrix_inverse_roundtrip() {
        let m = Mat4::trs(
            Vec3::new(1.5, -2.0, 0.25),
            Vec3::new(0.3, -0.8, 1.1),
            Vec3::new(2.0, 0.5, 1.25),
        );
        let inv = m.inverse();
        let p = m * inv;
        for (i, col) in p.cols.iter().enumerate() {
            for j in 0..4 {
                let expected = if i == j { 1.0 } else { 0.0 };
                assert!((col[j] - expected).abs() < 1e-5, "{i},{j}: {col:?}");
            }
        }
        let m3 = m.mat3().inverse();
        let p3 = m.mat3() * m3;
        for (i, col) in p3.cols.iter().enumerate() {
            for j in 0..3 {
                let expected = if i == j { 1.0 } else { 0.0 };
                assert!((col[j] - expected).abs() < 1e-5);
            }
        }
    }

    #[test]
    fn look_at_faces_target() {
        let view = Mat4::look_at(Vec3::new(0.0, 0.0, 5.0), Vec3::ZERO, Vec3::Y);
        let center = view * Vec4::new(0.0, 0.0, 0.0, 1.0);
        assert!(center.x.abs() < 1e-6);
        assert!(center.y.abs() < 1e-6);
        assert!((center.z + 5.0).abs() < 1e-6);
    }

    #[test]
    fn perspective_maps_near_far() {
        let p = Mat4::perspective(1.0, 1.5, 0.1, 100.0);
        let near = p * Vec4::new(0.0, 0.0, -0.1, 1.0);
        let far = p * Vec4::new(0.0, 0.0, -100.0, 1.0);
        assert!((near.z / near.w + 1.0).abs() < 1e-5);
        assert!((far.z / far.w - 1.0).abs() < 1e-5);
    }
}
