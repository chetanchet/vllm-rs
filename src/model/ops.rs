/// Compute the dot product of two equal-length `f32` slices.
#[inline]
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "dot: length mismatch");
    let mut s0 = 0.0f32;
    let mut s1 = 0.0f32;
    let mut s2 = 0.0f32;
    let mut s3 = 0.0f32;

    let chunks_a = a.chunks_exact(4);
    let chunks_b = b.chunks_exact(4);
    let rem_a = chunks_a.remainder();
    let rem_b = chunks_b.remainder();

    for (ca, cb) in chunks_a.zip(chunks_b) {
        s0 += ca[0] * cb[0];
        s1 += ca[1] * cb[1];
        s2 += ca[2] * cb[2];
        s3 += ca[3] * cb[3];
    }

    let mut sum = (s0 + s1) + (s2 + s3);
    for (&xa, &xb) in rem_a.iter().zip(rem_b.iter()) {
        sum += xa * xb;
    }
    sum
}

/// Root Mean Square Layer Normalization:
/// `out[i] = (x[i] / sqrt(mean(x^2) + eps)) * weight[i]`.
pub fn rms_norm(out: &mut [f32], x: &[f32], weight: &[f32], eps: f32) {
    assert_eq!(out.len(), x.len(), "rms_norm: out/x length mismatch");
    assert_eq!(x.len(), weight.len(), "rms_norm: x/weight length mismatch");
    if x.is_empty() {
        return;
    }

    let mean_sq = dot(x, x) / (x.len() as f32);
    let inv_rms = 1.0f32 / (mean_sq + eps).sqrt();

    for ((o, &xv), &wv) in out.iter_mut().zip(x.iter()).zip(weight.iter()) {
        *o = xv * inv_rms * wv;
    }
}

/// Row-major matrix-vector multiply: `out = weight @ x` where
/// `weight` has shape `[rows, cols]`, `x` has length `cols`, and `out` has length `rows`.
pub fn matvec(out: &mut [f32], weight: &[f32], x: &[f32], rows: usize, cols: usize) {
    assert_eq!(out.len(), rows, "matvec: out length mismatch");
    assert_eq!(x.len(), cols, "matvec: x length mismatch");
    assert_eq!(
        weight.len(),
        rows * cols,
        "matvec: weight length mismatch"
    );

    if cols == 0 {
        out.fill(0.0);
        return;
    }

    for (o, row) in out.iter_mut().zip(weight.chunks_exact(cols)) {
        *o = dot(row, x);
    }
}

/// Row-major matrix multiply: `out = a @ b` where
/// `a` is `[m, k]`, `b` is `[k, n]`, and `out` is `[m, n]`.
pub fn matmul(out: &mut [f32], a: &[f32], b: &[f32], m: usize, k: usize, n: usize) {
    assert_eq!(a.len(), m * k, "matmul: a length mismatch");
    assert_eq!(b.len(), k * n, "matmul: b length mismatch");
    assert_eq!(out.len(), m * n, "matmul: out length mismatch");

    out.fill(0.0);
    for i in 0..m {
        let a_row = &a[i * k..(i + 1) * k];
        let out_row = &mut out[i * n..(i + 1) * n];
        for (p, &a_ip) in a_row.iter().enumerate() {
            if a_ip == 0.0 {
                continue;
            }
            let b_row = &b[p * n..(p + 1) * n];
            for (o, &b_pj) in out_row.iter_mut().zip(b_row.iter()) {
                *o += a_ip * b_pj;
            }
        }
    }
}

/// Apply Rotary Position Embeddings (RoPE) in-place using the **NeoX / half-split**
/// convention (matching HuggingFace Llama `rotate_half`):
/// for each head of length `head_dim` and pair index `i in 0..head_dim / 2`,
/// rotates `(x[i], x[i + head_dim / 2])` by angle `pos / theta^(2*i / head_dim)`.
pub fn rope_inplace(
    vec: &mut [f32],
    num_heads: usize,
    head_dim: usize,
    pos: usize,
    theta: f32,
) {
    assert_eq!(head_dim % 2, 0, "rope_inplace: head_dim must be even");
    assert_eq!(
        vec.len(),
        num_heads * head_dim,
        "rope_inplace: vec length mismatch"
    );

    let half_dim = head_dim / 2;
    let inv_dim = 1.0f32 / (head_dim as f32);
    let pos_f = pos as f32;

    for i in 0..half_dim {
        let freq = 1.0f32 / theta.powf(((2 * i) as f32) * inv_dim);
        let (sin, cos) = (pos_f * freq).sin_cos();

        for h in 0..num_heads {
            let base = h * head_dim;
            let x0 = vec[base + i];
            let x1 = vec[base + i + half_dim];
            vec[base + i] = x0 * cos - x1 * sin;
            vec[base + i + half_dim] = x0 * sin + x1 * cos;
        }
    }
}

/// Sigmoid Linear Unit activation: `x * sigmoid(x)`.
#[inline]
pub fn silu(x: f32) -> f32 {
    x / (1.0f32 + (-x).exp())
}

/// Element-wise SwiGLU activation in-place: `gate[i] = silu(gate[i]) * up[i]`.
pub fn swiglu_inplace(gate: &mut [f32], up: &[f32]) {
    assert_eq!(gate.len(), up.len(), "swiglu_inplace: length mismatch");
    for (g, &u) in gate.iter_mut().zip(up.iter()) {
        *g = silu(*g) * u;
    }
}

/// Numerically stable softmax in-place over `x`.
pub fn softmax_inplace(x: &mut [f32]) {
    if x.is_empty() {
        return;
    }

    let mut max_val = f32::NEG_INFINITY;
    for &v in x.iter() {
        if v > max_val {
            max_val = v;
        }
    }

    if !max_val.is_finite() {
        if max_val.is_sign_negative() {
            x.fill(0.0);
        } else {
            let mut count = 0.0f32;
            for v in x.iter_mut() {
                if v.is_infinite() && v.is_sign_positive() {
                    *v = 1.0;
                    count += 1.0;
                } else {
                    *v = 0.0;
                }
            }
            if count > 0.0 {
                let inv = 1.0f32 / count;
                for v in x.iter_mut() {
                    *v *= inv;
                }
            }
        }
        return;
    }

    let mut sum = 0.0f32;
    for v in x.iter_mut() {
        let e = (*v - max_val).exp();
        *v = e;
        sum += e;
    }

    if sum > 0.0 {
        let inv = 1.0f32 / sum;
        for v in x.iter_mut() {
            *v *= inv;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dot_product_basic_and_remainder() {
        let a = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let b = [6.0, 5.0, 4.0, 3.0, 2.0, 1.0];
        // 6 + 10 + 12 + 12 + 10 + 6 = 56
        assert!((dot(&a, &b) - 56.0).abs() < 1e-6);
        assert_eq!(dot(&[], &[]), 0.0);
    }

    #[test]
    fn rms_norm_matches_definition() {
        let x = [1.0f32, 2.0, 3.0, 4.0];
        let w = [1.0f32, 0.5, 2.0, 1.5];
        let eps = 1e-5;
        let mut out = [0.0f32; 4];
        rms_norm(&mut out, &x, &w, eps);

        let rms = ((1.0 + 4.0 + 9.0 + 16.0) / 4.0 + eps).sqrt();
        for i in 0..4 {
            let expected = (x[i] / rms) * w[i];
            assert!((out[i] - expected).abs() < 1e-6);
        }
    }

    #[test]
    fn matvec_and_matmul_agree() {
        let a = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0]; // 2x3
        let x = [0.5f32, -1.0, 2.0]; // 3
        let mut mv = [0.0f32; 2];
        matvec(&mut mv, &a, &x, 2, 3);
        let mut mm = [0.0f32; 2];
        matmul(&mut mm, &a, &x, 2, 3, 1);

        assert!((mv[0] - 4.5).abs() < 1e-6);
        assert!((mv[1] - 9.0).abs() < 1e-6);
        assert!((mv[0] - mm[0]).abs() < 1e-6);
        assert!((mv[1] - mm[1]).abs() < 1e-6);
    }

    #[test]
    fn rope_preserves_norm_and_relative_dot() {
        let q0 = [0.3f32, -0.7, 1.2, 0.4, -0.5, 0.9, 0.2, -0.1];
        let k0 = [-0.4f32, 0.8, 0.1, -0.6, 0.7, -0.2, 0.5, 0.3];

        let mut q1 = q0;
        let mut k1 = k0;
        rope_inplace(&mut q1, 2, 4, 5, 10_000.0);
        rope_inplace(&mut k1, 2, 4, 2, 10_000.0);

        let mut q2 = q0;
        let mut k2 = k0;
        rope_inplace(&mut q2, 2, 4, 17, 10_000.0);
        rope_inplace(&mut k2, 2, 4, 14, 10_000.0);

        // Norm preservation per vector.
        assert!((dot(&q0, &q0) - dot(&q1, &q1)).abs() < 1e-5);
        assert!((dot(&k0, &k0) - dot(&k1, &k1)).abs() < 1e-5);

        // Relative position invariance (5 - 2 == 17 - 14 == 3).
        let d1 = dot(&q1[..4], &k1[..4]);
        let d2 = dot(&q2[..4], &k2[..4]);
        assert!((d1 - d2).abs() < 1e-5);

        // pos=0 is identity.
        let mut q_id = q0;
        rope_inplace(&mut q_id, 2, 4, 0, 10_000.0);
        for i in 0..q0.len() {
            assert!((q_id[i] - q0[i]).abs() < 1e-6);
        }
    }

    #[test]
    fn swiglu_and_softmax_work() {
        assert!((silu(0.0) - 0.0).abs() < 1e-6);
        assert!((silu(1.0) - 0.7310586).abs() < 1e-6);

        let mut gate = [0.0f32, 1.0, -2.0];
        let up = [3.0f32, 2.0, 4.0];
        swiglu_inplace(&mut gate, &up);
        assert!((gate[0] - 0.0).abs() < 1e-6);
        assert!((gate[1] - silu(1.0) * 2.0).abs() < 1e-6);
        assert!((gate[2] - silu(-2.0) * 4.0).abs() < 1e-6);

        // Large shifted logits must remain finite and sum to 1.
        let mut logits = [1000.0f32, 1001.0, 1002.0];
        softmax_inplace(&mut logits);
        let sum: f32 = logits.iter().sum();
        assert!((sum - 1.0).abs() < 1e-6);
        assert!(logits[2] > logits[1] && logits[1] > logits[0]);
    }
}
