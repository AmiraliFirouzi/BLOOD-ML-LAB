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
    mean: [f64; DIMS],
    covariance: [f64; DIMS * DIMS],
    eigenvalues: [f64; DIMS],
    eigenvectors: [f64; DIMS * DIMS],
    ratios: [f64; DIMS],
    total_variance: f64,
    iterations: u64,
}

fn initial_vector(component: usize) -> [f64; DIMS] {
    let seed = component as u64 + 1;
    let mut v = [0.0f64; DIMS];
    let mut ss = 0.0f64;
    for j in 0..DIMS {
        let h = hash32(seed * 1000003 + j as u64 * 7919 + 12345);
        let x = h as f64 / 4294967296.0 - 0.5;
        v[j] = x;
        ss += x * x;
    }
    let norm = ss.sqrt();
    for j in 0..DIMS {
        v[j] /= norm;
    }
    v
}

fn fit_pca(data: &[f64], n: usize, components: usize) -> Result<PcaModel, i32> {
    let dims = DIMS;
    let mut mean = [0.0f64; DIMS];
    let mut mean_c = [0.0f64; DIMS];
    for i in 0..n {
        for j in 0..dims {
            kahan_add(&mut mean[j], &mut mean_c[j], data[i * dims + j]);
        }
    }
    let nf = n as f64;
    let mut out_mean = [0.0f64; DIMS];
    for j in 0..dims {
        out_mean[j] = mean[j] / nf;
    }
    let mut cov_sum = [0.0f64; DIMS * DIMS];
    let mut cov_comp = [0.0f64; DIMS * DIMS];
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
    let mut covariance = [0.0f64; DIMS * DIMS];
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

    let mut residual = covariance;
    let mut eigenvalues = [0.0f64; DIMS];
    let mut eigenvectors = [0.0f64; DIMS * DIMS];
    let mut ratios = [0.0f64; DIMS];
    let mut iterations = 0u64;

    for comp in 0..components {
        let mut residual_max = 0.0f64;
        for idx in 0..dims * dims {
            let mag = residual[idx].abs();
            if mag > residual_max {
                residual_max = mag;
            }
        }
        if residual_max <= total * TOL {
            return Err(2);
        }
        let mut v = initial_vector(comp);
        let mut w = [0.0f64; DIMS];
        let mut next = [0.0f64; DIMS];
        let mut converged = false;
        for _ in 0..MAX_ITER {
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
            if diff_sq.sqrt() <= TOL {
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
        if lambda < 0.0 || lambda <= total * TOL {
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

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let large = args.len() > 1 && args[1] == "--large";
    let n = if large { LARGE_N } else { N };
    let data = make_data(n);
    if args.len() > 1 && args[1] == "--sweep" {
        for k in 1..=DIMS {
            let m = fit_pca(&data, n, k).expect("fit failed");
            let mut cumulative = 0.0f64;
            for c in 0..k {
                cumulative += m.ratios[c];
            }
            println!("{},{}", k, cumulative);
        }
        return;
    }
    let t0 = Instant::now();
    let m = fit_pca(&data, n, COMPONENTS).expect("fit failed");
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
        n, DIMS, COMPONENTS, MAX_ITER, TOL, m.iterations,
        m.total_variance,
        m.mean[0], m.mean[1], m.mean[2], m.mean[3],
        cov[0], cov[1], cov[2], cov[3], cov[5], cov[6], cov[7],
        cov[10], cov[11], cov[15],
        m.eigenvalues[0], m.eigenvalues[1], m.ratios[0], m.ratios[1],
        ev[0], ev[1], ev[2], ev[3], ev[4], ev[5], ev[6], ev[7],
        fit_ns
    );
}
