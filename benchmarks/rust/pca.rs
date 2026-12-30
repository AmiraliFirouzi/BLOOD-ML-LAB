//! Safe Rust baseline for the PCA benchmark.
//! Same 4D dataset, population covariance with Kahan sums, deterministic power iteration
//! with orthogonalization and Hotelling deflation, canonical eigenvector signs, and
//! convergence tolerance as benchmarks/blood/pca/main.blood. Only the fit is timed.
//! Default mode prints one key=value line; `--sweep` prints
//! `components,cumulative_explained_variance` for 1..4 components (not timed).
//!
//! Build:
//!   rustc -C opt-level=3 -o results/tmp/pca_rust benchmarks/rust/pca.rs

use std::time::Instant;

const DIMS: usize = 4;
const MAX_DIMS: usize = 4;
const COMPONENTS: usize = 2;
const MAX_ITER: u64 = 500;
const TOL: f64 = 1e-12;
const N: usize = 100000;
const LARGE_N: usize = 5000000;

fn hash32(i: u64) -> u64 {
    let h0 = i.wrapping_mul(2654435761).wrapping_add(1013904223) % 4294967296;
    let h1 = h0 ^ (h0 / 65536);
    let h2 = h1.wrapping_mul(1597334677).wrapping_add(3812015801) % 4294967296;
    h2 ^ (h2 / 8192)
}

fn make_data(n: usize) -> Vec<f64> {
    let mut data = vec![0.0f64; n * DIMS];
    for i in 0..n {
        let ii = i as u64;
        let z0 = 2.0 * (hash32(ii + 17) as f64 / 4294967296.0) - 1.0;
        let z1 = 2.0 * (hash32(ii + 100020) as f64 / 4294967296.0) - 1.0;
        let z2 = 2.0 * (hash32(ii + 200023) as f64 / 4294967296.0) - 1.0;
        let z3 = 2.0 * (hash32(ii + 300026) as f64 / 4294967296.0) - 1.0;
        let w0 = 3.0 * z0;
        let w1 = 2.0 * z1;
        let w2 = z2;
        let w3 = 0.5 * z3;
        data[i * DIMS] = 0.5 * (w0 + w1 + w2 + w3);
        data[i * DIMS + 1] = 0.5 * (w0 - w1 + w2 - w3);
        data[i * DIMS + 2] = 0.5 * (w0 + w1 - w2 - w3);
        data[i * DIMS + 3] = 0.5 * (w0 - w1 - w2 + w3);
    }
    data
}

fn kahan_add(sum: &mut f64, c: &mut f64, x: f64) {
    let y = x - *c;
    let t = *sum + y;
    *c = (t - *sum) - y;
    *sum = t;
}

struct PcaModel {
    mean: [f64; MAX_DIMS],
    covariance: [f64; MAX_DIMS * MAX_DIMS],
    eigenvalues: [f64; MAX_DIMS],
    eigenvectors: [f64; MAX_DIMS * MAX_DIMS],
    ratios: [f64; MAX_DIMS],
    total_variance: f64,
    iterations: u64,
}

fn initial_vector(component: usize, dims: usize) -> [f64; MAX_DIMS] {
    let seed = component as u64 + 1;
    let mut v = [0.0f64; MAX_DIMS];
    let mut ss = 0.0f64;
    for j in 0..dims {
        let h = hash32(seed * 1000003 + j as u64 * 7919 + 12345);
        let x = h as f64 / 4294967296.0 - 0.5;
        v[j] = x;
        ss += x * x;
    }
    let norm = ss.sqrt();
    for j in 0..dims {
        v[j] /= norm;
    }
    v
}

#[inline(never)]
fn fit_pca(
    data: &[f64],
    n: usize,
    dims: usize,
    components: usize,
    max_iter: u64,
    tol: f64,
) -> Result<PcaModel, i32> {
    let mut constant_col = [false; MAX_DIMS];
    for j in 0..dims {
        let first = data[j];
        let mut same = true;
        for i in 1..n {
            if data[i * dims + j] != first {
                same = false;
                break;
            }
        }
        constant_col[j] = same;
    }
    let mut mean = [0.0f64; MAX_DIMS];
    let mut mean_c = [0.0f64; MAX_DIMS];
    for i in 0..n {
        for j in 0..dims {
            kahan_add(&mut mean[j], &mut mean_c[j], data[i * dims + j]);
        }
    }
    let nf = n as f64;
    let mut out_mean = [0.0f64; MAX_DIMS];
    for j in 0..dims {
        out_mean[j] = if constant_col[j] { data[j] } else { mean[j] / nf };
    }
    let mut cov_sum = [0.0f64; MAX_DIMS * MAX_DIMS];
    let mut cov_comp = [0.0f64; MAX_DIMS * MAX_DIMS];
    for i in 0..n {
        for a in 0..dims {
            let da = data[i * dims + a] - out_mean[a];
            for b in a..dims {
                let db = data[i * dims + b] - out_mean[b];
                let idx = a * dims + b;
                kahan_add(&mut cov_sum[idx], &mut cov_comp[idx], da * db);
            }
        }
    }
    let mut covariance = [0.0f64; MAX_DIMS * MAX_DIMS];
    for a in 0..dims {
        for b in a..dims {
            let val = cov_sum[a * dims + b] / nf;
            covariance[a * dims + b] = val;
            covariance[b * dims + a] = val;
        }
    }
    let mut total = 0.0f64;
    for j in 0..dims {
        total += covariance[j * dims + j];
    }
    if !(total > 0.0) {
        return Err(2);
    }

    let mut residual = covariance;
    let mut eigenvalues = [0.0f64; MAX_DIMS];
    let mut eigenvectors = [0.0f64; MAX_DIMS * MAX_DIMS];
    let mut ratios = [0.0f64; MAX_DIMS];
    let mut iterations = 0u64;

    for comp in 0..components {
        let mut residual_norm_sq = 0.0f64;
        for idx in 0..dims * dims {
            residual_norm_sq += residual[idx] * residual[idx];
        }
        if residual_norm_sq.sqrt() <= total * tol {
            return Err(2);
        }
        let mut v = initial_vector(comp, dims);
        let mut w = [0.0f64; MAX_DIMS];
        let mut next = [0.0f64; MAX_DIMS];
        let mut converged = false;
        for _ in 0..max_iter {
            iterations += 1;
            for i in 0..dims {
                let mut acc = 0.0f64;
                for j in 0..dims {
                    acc += residual[i * dims + j] * v[j];
                }
                w[i] = acc;
            }
            for _pass in 0..2 {
                for prev in 0..comp {
                    let mut dot = 0.0f64;
                    for i in 0..dims {
                        dot += w[i] * eigenvectors[prev * dims + i];
                    }
                    for i in 0..dims {
                        w[i] -= dot * eigenvectors[prev * dims + i];
                    }
                }
            }
            let mut norm_sq = 0.0f64;
            for i in 0..dims {
                norm_sq += w[i] * w[i];
            }
            let norm = norm_sq.sqrt();
            for i in 0..dims {
                next[i] = w[i] / norm;
            }
            let mut diff_sq = 0.0f64;
            for i in 0..dims {
                let d = next[i] - v[i];
                diff_sq += d * d;
            }
            for i in 0..dims {
                v[i] = next[i];
            }
            if diff_sq.sqrt() <= tol {
                converged = true;
                break;
            }
        }
        if !converged {
            return Err(1);
        }
        let mut sign_idx = 0usize;
        let mut best_abs = v[0].abs();
        for j in 1..dims {
            let a = v[j].abs();
            if a > best_abs {
                best_abs = a;
                sign_idx = j;
            }
        }
        if v[sign_idx] < 0.0 {
            for j in 0..dims {
                v[j] = -v[j];
            }
        }
        let mut lambda = 0.0f64;
        for i in 0..dims {
            let mut row = 0.0f64;
            for j in 0..dims {
                row += covariance[i * dims + j] * v[j];
            }
            lambda += v[i] * row;
        }
        if lambda < 0.0 || lambda <= total * tol {
            return Err(2);
        }
        eigenvalues[comp] = lambda;
        ratios[comp] = lambda / total;
        for j in 0..dims {
            eigenvectors[comp * dims + j] = v[j];
        }
        for i in 0..dims {
            for j in 0..dims {
                residual[i * dims + j] -= lambda * v[i] * v[j];
            }
        }
    }

    Ok(PcaModel {
        mean: out_mean,
        covariance,
        eigenvalues,
        eigenvectors,
        ratios,
        total_variance: total,
        iterations,
    })
}

fn edge_close(a: f64, b: f64, tol: f64) -> bool {
    (a - b).abs() <= tol
}

fn edge_check() -> i32 {
    let constant = [0.1f64; 16];
    if fit_pca(&constant, 4, 4, 1, 500, 1e-12).err() != Some(2) {
        return 1;
    }
    let collinear = [
        1.0, 1.0, 0.0, 0.0, 2.0, 2.0, 0.0, 0.0,
        -1.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    ];
    if fit_pca(&collinear, 4, 4, 2, 500, 1e-12).err() != Some(2) {
        return 2;
    }
    let make_weak = |b: f64| -> [f64; 16] {
        let mut data = [0.0f64; 16];
        for row in 0..4 {
            let su = if row == 0 || row == 1 { 1.0 } else { -1.0 };
            let sv = if row == 0 || row == 2 { 1.0 } else { -1.0 };
            for j in 0..4 {
                let u = 0.5;
                let v = if j % 2 == 0 { 0.5 } else { -0.5 };
                data[row * 4 + j] = su * u + sv * b * v;
            }
        }
        data
    };
    let weak = make_weak(3.9e-12f64.sqrt());
    let m = match fit_pca(&weak, 4, 4, 2, 500, 1e-12) {
        Ok(model) => model,
        Err(_) => return 3,
    };
    if !edge_close(m.eigenvalues[0], 1.0, 1e-9) {
        return 4;
    }
    if !edge_close(m.eigenvalues[1], 3.9e-12, 1e-14) {
        return 5;
    }
    let mut n0 = 0.0;
    let mut n1 = 0.0;
    let mut dot = 0.0;
    for j in 0..4 {
        let a0 = m.eigenvectors[j];
        let a1 = m.eigenvectors[4 + j];
        n0 += a0 * a0;
        n1 += a1 * a1;
        dot += a0 * a1;
    }
    if !edge_close(n0, 1.0, 1e-9) || !edge_close(n1, 1.0, 1e-9) || dot.abs() > 1e-7 {
        return 6;
    }
    let very_weak = make_weak(0.5e-12f64.sqrt());
    if fit_pca(&very_weak, 4, 4, 2, 500, 1e-12).err() != Some(2) {
        return 7;
    }
    0
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() > 1 && args[1] == "--edge-check" {
        let status = edge_check();
        if status == 0 {
            println!("pca edge check: ok");
        } else {
            eprintln!("pca edge check: failed ({})", status);
        }
        std::process::exit(status);
    }
    let large = args.len() > 1 && args[1] == "--large";
    let n = std::hint::black_box(if large { LARGE_N } else { N });
    let dims = std::hint::black_box(DIMS);
    let components = std::hint::black_box(COMPONENTS);
    let max_iter = std::hint::black_box(MAX_ITER);
    let tol = std::hint::black_box(TOL);
    let data = make_data(n);
    if args.len() > 1 && args[1] == "--sweep" {
        for k in 1..=dims {
            let m = fit_pca(&data, n, dims, k, max_iter, tol).expect("fit failed");
            let mut cumulative = 0.0f64;
            for c in 0..k {
                cumulative += m.ratios[c];
            }
            println!("{},{}", k, cumulative);
        }
        return;
    }
    let t0 = Instant::now();
    let m = fit_pca(&data, n, dims, components, max_iter, tol).expect("fit failed");
    let fit_ns = t0.elapsed().as_nanos() as u64;
    let cov = &m.covariance;
    let ev = &m.eigenvectors;
    println!(
        "lang=rust n={} dims={} components={} max_iter={} tol={} iterations={} \
         total_variance={} mean_0={} mean_1={} mean_2={} mean_3={} \
         cov_00={} cov_01={} cov_02={} cov_03={} cov_11={} cov_12={} cov_13={} \
         cov_22={} cov_23={} cov_33={} eigenvalue_0={} eigenvalue_1={} \
         explained_ratio_0={} explained_ratio_1={} eigenvector_0_0={} eigenvector_0_1={} \
         eigenvector_0_2={} eigenvector_0_3={} eigenvector_1_0={} eigenvector_1_1={} \
         eigenvector_1_2={} eigenvector_1_3={} fit_ns={}",
        n, dims, components, max_iter, tol, m.iterations,
        m.total_variance,
        m.mean[0], m.mean[1], m.mean[2], m.mean[3],
        cov[0], cov[1], cov[2], cov[3], cov[5], cov[6], cov[7],
        cov[10], cov[11], cov[15],
        m.eigenvalues[0], m.eigenvalues[1], m.ratios[0], m.ratios[1],
        ev[0], ev[1], ev[2], ev[3], ev[4], ev[5], ev[6], ev[7],
        fit_ns
    );
}
