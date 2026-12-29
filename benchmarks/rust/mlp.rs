//! Safe Rust baseline for the two-layer MLP backpropagation benchmark.
//! Same data, deterministic initialization, sigmoid, softplus cross-entropy,
//! Kahan-compensated gradient sums, full-batch update rule, and hyperparameters
//! as benchmarks/blood/mlp/main.blood. Only the fit is timed.
//! Default mode prints one key=value line. `--history` prints `epoch,train_loss`
//! for epochs 0..300 (loss before each update, then the final loss), not timed.
//!
//! Build:
//!   rustc -C opt-level=3 -o results/tmp/mlp_rust benchmarks/rust/mlp.rs

use std::time::Instant;

const N_TRAIN: usize = 1000;
const N_TEST: usize = 400;
const HIDDEN: usize = 4;
const EPOCHS: usize = 300;
const LR: f64 = 2.0;
const SEED: u64 = 7;
const SPREAD: f64 = 0.6;

#[derive(Clone, Copy)]
struct Sample {
    x1: f64,
    x2: f64,
    label: bool,
}

#[derive(Clone, Copy)]
struct Model {
    w1x1: [f64; HIDDEN],
    w1x2: [f64; HIDDEN],
    b1: [f64; HIDDEN],
    w2: [f64; HIDDEN],
    b2: f64,
}

#[derive(Clone, Copy)]
struct Gradient {
    w1x1: [f64; HIDDEN],
    w1x2: [f64; HIDDEN],
    b1: [f64; HIDDEN],
    w2: [f64; HIDDEN],
    b2: f64,
}

fn hash32(i: u64) -> u64 {
    let h0 = i.wrapping_mul(2654435761).wrapping_add(1013904223) % 4294967296;
    let h1 = h0 ^ (h0 / 65536);
    let h2 = h1.wrapping_mul(1597334677).wrapping_add(3812015801) % 4294967296;
    h2 ^ (h2 / 8192)
}

fn mlp_weight(seed: u64, index: u64) -> f64 {
    let base = (seed % 4294967296).wrapping_mul(1000003);
    let h = hash32(base.wrapping_add(index.wrapping_mul(7919)).wrapping_add(12345));
    h as f64 / 4294967296.0 - 0.5
}

fn make_data(start: u64, n: usize) -> Vec<Sample> {
    let mut pts = Vec::with_capacity(n);
    for k in 0..n {
        let i = start + k as u64;
        let q = i % 4;
        let cx = if q == 1 || q == 3 { 1.0 } else { -1.0 };
        let cy = if q >= 2 { 1.0 } else { -1.0 };
        let label = q == 0 || q == 3;
        let u1 = hash32(i) as f64 / 4294967296.0;
        let u2 = hash32(i + 100003) as f64 / 4294967296.0;
        pts.push(Sample {
            x1: cx + SPREAD * (2.0 * u1 - 1.0),
            x2: cy + SPREAD * (2.0 * u2 - 1.0),
            label,
        });
    }
    pts
}

fn sigmoid(z: f64) -> f64 {
    if z >= 0.0 {
        1.0 / (1.0 + (-z).exp())
    } else {
        let e = z.exp();
        e / (1.0 + e)
    }
}

fn softplus(z: f64) -> f64 {
    let m = if z > 0.0 { z } else { 0.0 };
    m + (-z.abs()).exp().ln_1p()
}

fn init_model() -> Model {
    let mut m = Model {
        w1x1: [0.0; HIDDEN],
        w1x2: [0.0; HIDDEN],
        b1: [0.0; HIDDEN],
        w2: [0.0; HIDDEN],
        b2: 0.0,
    };
    for j in 0..HIDDEN {
        m.w1x1[j] = mlp_weight(SEED, j as u64);
        m.w1x2[j] = mlp_weight(SEED, HIDDEN as u64 + j as u64);
        m.b1[j] = 0.0;
        m.w2[j] = mlp_weight(SEED, 2 * HIDDEN as u64 + j as u64);
    }
    m.b2 = 0.0;
    m
}

fn kahan_add(sum: &mut f64, c: &mut f64, x: f64) {
    let y = x - *c;
    let t = *sum + y;
    *c = (t - *sum) - y;
    *sum = t;
}

fn mlp_gradient(m: &Model, data: &[Sample], n: usize) -> Gradient {
    let mut g = [0.0f64; 4 * HIDDEN + 1];
    let mut c = [0.0f64; 4 * HIDDEN + 1];
    let mut hs = [0.0f64; HIDDEN];
    for i in 0..n {
        let x1 = data[i].x1;
        let x2 = data[i].x2;
        for j in 0..HIDDEN {
            let pre = m.w1x1[j] * x1 + m.w1x2[j] * x2 + m.b1[j];
            hs[j] = sigmoid(pre);
        }
        let mut z = m.b2;
        for j in 0..HIDDEN {
            z += m.w2[j] * hs[j];
        }
        let p = sigmoid(z);
        let target = if data[i].label { 1.0 } else { 0.0 };
        let delta = p - target;

        kahan_add(&mut g[4 * HIDDEN], &mut c[4 * HIDDEN], delta);
        for j in 0..HIDDEN {
            let hj = hs[j];
            kahan_add(
                &mut g[3 * HIDDEN + j],
                &mut c[3 * HIDDEN + j],
                delta * hj,
            );
            let d_h = delta * m.w2[j] * hj * (1.0 - hj);
            kahan_add(&mut g[2 * HIDDEN + j], &mut c[2 * HIDDEN + j], d_h);
            kahan_add(&mut g[j], &mut c[j], d_h * x1);
            kahan_add(&mut g[HIDDEN + j], &mut c[HIDDEN + j], d_h * x2);
        }
    }
    let nf = n as f64;
    let mut out = Gradient {
        w1x1: [0.0; HIDDEN],
        w1x2: [0.0; HIDDEN],
        b1: [0.0; HIDDEN],
        w2: [0.0; HIDDEN],
        b2: 0.0,
    };
    for j in 0..HIDDEN {
        out.w1x1[j] = g[j] / nf;
        out.w1x2[j] = g[HIDDEN + j] / nf;
        out.b1[j] = g[2 * HIDDEN + j] / nf;
        out.w2[j] = g[3 * HIDDEN + j] / nf;
    }
    out.b2 = g[4 * HIDDEN] / nf;
    out
}

fn apply_gradient(m: &Model, g: &Gradient) -> Model {
    let mut next = *m;
    for j in 0..HIDDEN {
        next.w1x1[j] = m.w1x1[j] - LR * g.w1x1[j];
        next.w1x2[j] = m.w1x2[j] - LR * g.w1x2[j];
        next.b1[j] = m.b1[j] - LR * g.b1[j];
        next.w2[j] = m.w2[j] - LR * g.w2[j];
    }
    next.b2 = m.b2 - LR * g.b2;
    next
}

fn fit(data: &[Sample], n: usize) -> Model {
    let mut m = init_model();
    for _ in 0..EPOCHS {
        let g = mlp_gradient(&m, data, n);
        m = apply_gradient(&m, &g);
    }
    m
}

fn score(m: &Model, x1: f64, x2: f64) -> f64 {
    let mut z = m.b2;
    for j in 0..HIDDEN {
        let pre = m.w1x1[j] * x1 + m.w1x2[j] * x2 + m.b1[j];
        z += m.w2[j] * sigmoid(pre);
    }
    z
}

fn log_loss(m: &Model, data: &[Sample], n: usize) -> f64 {
    let mut total = 0.0f64;
    let mut c = 0.0f64;
    for i in 0..n {
        let z = score(m, data[i].x1, data[i].x2);
        let li = if data[i].label { softplus(-z) } else { softplus(z) };
        kahan_add(&mut total, &mut c, li);
    }
    total / n as f64
}

fn accuracy(m: &Model, data: &[Sample], n: usize) -> f64 {
    let mut correct = 0usize;
    for i in 0..n {
        let predicted = score(m, data[i].x1, data[i].x2) >= 0.0;
        if predicted == data[i].label {
            correct += 1;
        }
    }
    correct as f64 / n as f64
}

fn predicted_positives(m: &Model, data: &[Sample], n: usize) -> usize {
    let mut positives = 0usize;
    for i in 0..n {
        if score(m, data[i].x1, data[i].x2) >= 0.0 {
            positives += 1;
        }
    }
    positives
}

fn main() {
    let train = make_data(0, N_TRAIN);
    let holdout = make_data(N_TRAIN as u64, N_TEST);
    let history_mode = std::env::args().nth(1).as_deref() == Some("--history");
    if history_mode {
        let mut m = init_model();
        for epoch in 0..=EPOCHS {
            println!("{},{}", epoch, log_loss(&m, &train, N_TRAIN));
            if epoch == EPOCHS {
                break;
            }
            let g = mlp_gradient(&m, &train, N_TRAIN);
            m = apply_gradient(&m, &g);
        }
        return;
    }

    let t0 = Instant::now();
    let m = fit(&train, N_TRAIN);
    let fit_ns = t0.elapsed().as_nanos() as u64;
    let train_loss = log_loss(&m, &train, N_TRAIN);
    let train_acc = accuracy(&m, &train, N_TRAIN);
    let test_loss = log_loss(&m, &holdout, N_TEST);
    let test_acc = accuracy(&m, &holdout, N_TEST);
    let positives = predicted_positives(&m, &holdout, N_TEST);
    println!(
        "lang=rust n={} test_n={} hidden={} epochs={} lr={} seed={} spread={} \
         w1x1_0={} w1x1_1={} w1x1_2={} w1x1_3={} w1x2_0={} w1x2_1={} w1x2_2={} \
         w1x2_3={} b1_0={} b1_1={} b1_2={} b1_3={} w2_0={} w2_1={} w2_2={} w2_3={} \
         b2={} train_loss={} train_accuracy={} test_loss={} test_accuracy={} \
         predicted_true={} fit_ns={}",
        N_TRAIN, N_TEST, HIDDEN, EPOCHS, LR, SEED, SPREAD,
        m.w1x1[0], m.w1x1[1], m.w1x1[2], m.w1x1[3],
        m.w1x2[0], m.w1x2[1], m.w1x2[2], m.w1x2[3],
        m.b1[0], m.b1[1], m.b1[2], m.b1[3],
        m.w2[0], m.w2[1], m.w2[2], m.w2[3], m.b2,
        train_loss, train_acc, test_loss, test_acc, positives, fit_ns
    );
}
