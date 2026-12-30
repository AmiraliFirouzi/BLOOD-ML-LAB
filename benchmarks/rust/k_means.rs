//! Safe Rust baseline for the k-means benchmark.
//! Same dataset, SplitMix64 seeded k-means++ initialization, Lloyd iterations, tie rules and
//! empty-cluster recovery as benchmarks/blood/k_means/main.blood. Only the fit is timed.
//! Default mode prints one key=value line; `--history` prints `iteration,inertia` (not timed).
//!
//! Build:
//!   rustc -C opt-level=3 -o results/tmp/k_means_rust benchmarks/rust/k_means.rs

use std::time::Instant;

const N: usize = 12000;
const DIMS: usize = 2;
const K: usize = 6;
const MAX_ITER: u64 = 50;
const SEED: u64 = 7;
const SPREAD: f64 = 4.0;

struct Rng {
    state: u64,
}

impl Rng {
    fn new(seed: u64) -> Self {
        Rng { state: seed }
    }

    fn next(&mut self) -> u64 {
        self.state = self.state.wrapping_add(11400714819323198485);
        let z = self.state;
        let z1 = (z ^ (z >> 30)).wrapping_mul(13787848793156543929);
        let z2 = (z1 ^ (z1 >> 27)).wrapping_mul(10723151780598845931);
        z2 ^ (z2 >> 31)
    }

    fn below(&mut self, n: u64) -> u64 {
        let skip = (0u64.wrapping_sub(n)) % n;
        loop {
            let x = self.next();
            if x >= skip {
                return x % n;
            }
        }
    }

    fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 * 0.00000000000000011102230246251565
    }
}

fn hash32(i: u64) -> u64 {
    let h0 = i.wrapping_mul(2654435761).wrapping_add(1013904223) % 4294967296;
    let h1 = h0 ^ (h0 / 65536);
    let h2 = h1.wrapping_mul(1597334677).wrapping_add(3812015801) % 4294967296;
    h2 ^ (h2 / 8192)
}

fn make_data() -> Vec<f64> {
    let mut data = vec![0.0f64; N * DIMS];
    for i in 0..N {
        let c = (i % K) as u64;
        let cx = (c % 3) as f64 * 8.0;
        let cy = (c / 3) as f64 * 8.0;
        let u1 = hash32(i as u64) as f64 / 4294967296.0;
        let u2 = hash32(i as u64 + 100003) as f64 / 4294967296.0;
        data[i * DIMS] = cx + SPREAD * (2.0 * u1 - 1.0);
        data[i * DIMS + 1] = cy + SPREAD * (2.0 * u2 - 1.0);
    }
    data
}

fn row_d2(data: &[f64], i: usize, centroids: &[f64], c: usize, dims: usize) -> f64 {
    let mut d = 0.0;
    for j in 0..dims {
        let diff = data[i * dims + j] - centroids[c * dims + j];
        d += diff * diff;
    }
    d
}

struct Model {
    iterations: u64,
    inertia: f64,
    centroids: Vec<f64>,
    history: Vec<f64>,
}

#[inline(never)]
fn fit_kmeans(
    data: &[f64],
    n: usize,
    dims: usize,
    k: usize,
    max_iter: u64,
    seed: u64,
) -> Result<Model, ()> {
    let mut centroids = vec![0.0f64; k * dims];
    let mut labels = vec![0u64; n];
    let mut new_labels = vec![0u64; n];
    let mut counts = vec![0u64; k];
    let mut new_counts = vec![0u64; k];
    let mut distances = vec![0.0f64; n];
    let mut nearest = vec![0.0f64; n];
    let mut sums = vec![0.0f64; k * dims];
    let mut new_centroids = vec![0.0f64; k * dims];
    let mut history = Vec::with_capacity(max_iter as usize);
    let mut chosen = vec![false; n];

    let mut rng = Rng::new(seed);
    let first = rng.below(n as u64) as usize;
    chosen[first] = true;
    for j in 0..dims {
        centroids[j] = data[first * dims + j];
    }
    let mut placed = 1usize;
    while placed < k {
        let mut total = 0.0f64;
        for i in 0..n {
            let mut best = row_d2(data, i, &centroids, 0, dims);
            for c in 1..placed {
                let d = row_d2(data, i, &centroids, c, dims);
                if d < best {
                    best = d;
                }
            }
            nearest[i] = best;
            total += best;
        }
        let mut pick = n;
        if total > 0.0 {
            let mut rem = rng.unit() * total;
            for i in 0..n {
                if rem < nearest[i] {
                    pick = i;
                    break;
                }
                rem -= nearest[i];
            }
            if pick == n {
                for i in 0..n {
                    if nearest[i] > 0.0 {
                        pick = i;
                    }
                }
            }
        }
        if pick == n {
            for i in 0..n {
                if !chosen[i] {
                    pick = i;
                    break;
                }
            }
        }
        if pick == n {
            return Err(());
        }
        chosen[pick] = true;
        for j in 0..dims {
            centroids[placed * dims + j] = data[pick * dims + j];
        }
        placed += 1;
    }

    let mut has_prev = false;
    let mut iterations = 0u64;
    let mut final_inertia = 0.0f64;

    for iter in 1..=max_iter {
        for i in 0..n {
            let mut best = 0usize;
            let mut best_d = row_d2(data, i, &centroids, 0, dims);
            for c in 1..k {
                let d = row_d2(data, i, &centroids, c, dims);
                if d < best_d {
                    best_d = d;
                    best = c;
                }
            }
            new_labels[i] = best as u64;
            distances[i] = best_d;
        }
        for c in 0..k {
            new_counts[c] = 0;
        }
        for i in 0..n {
            new_counts[new_labels[i] as usize] += 1;
        }
        for e in 0..k {
            if new_counts[e] == 0 {
                let mut pick = n;
                let mut pick_d = 0.0f64;
                for i in 0..n {
                    if new_counts[new_labels[i] as usize] > 1 {
                        if pick == n || distances[i] > pick_d {
                            pick = i;
                            pick_d = distances[i];
                        }
                    }
                }
                if pick == n {
                    return Err(());
                }
                let old = new_labels[pick] as usize;
                new_counts[old] -= 1;
                new_labels[pick] = e as u64;
                new_counts[e] = 1;
            }
        }
        for v in sums.iter_mut() {
            *v = 0.0;
        }
        for c in 0..k {
            counts[c] = 0;
        }
        for i in 0..n {
            let lab = new_labels[i] as usize;
            counts[lab] += 1;
            for j in 0..dims {
                sums[lab * dims + j] += data[i * dims + j];
            }
        }
        for c in 0..k {
            let cnt = counts[c] as f64;
            for j in 0..dims {
                new_centroids[c * dims + j] = sums[c * dims + j] / cnt;
            }
        }
        let mut inertia_sum = 0.0f64;
        for i in 0..n {
            inertia_sum += row_d2(
                data,
                i,
                &new_centroids,
                new_labels[i] as usize,
                dims,
            );
        }
        history.push(inertia_sum);
        let mut same = has_prev;
        if has_prev {
            for i in 0..n {
                if new_labels[i] != labels[i] {
                    same = false;
                    break;
                }
            }
        }
        labels.copy_from_slice(&new_labels);
        centroids.copy_from_slice(&new_centroids);
        iterations = iter;
        final_inertia = inertia_sum;
        if same && has_prev {
            break;
        }
        has_prev = true;
    }

    Ok(Model {
        iterations,
        inertia: final_inertia,
        centroids,
        history,
    })
}

fn main() {
    let data = make_data();
    let n = std::hint::black_box(N);
    let dims = std::hint::black_box(DIMS);
    let k = std::hint::black_box(K);
    let max_iter = std::hint::black_box(MAX_ITER);
    let seed = std::hint::black_box(SEED);
    let history_mode = std::env::args().nth(1).as_deref() == Some("--history");
    if history_mode {
        let m = fit_kmeans(&data, n, dims, k, max_iter, seed).expect("fit failed");
        for (t, value) in m.history.iter().enumerate() {
            println!("{},{}", t + 1, value);
        }
        return;
    }

    let t0 = Instant::now();
    let m = fit_kmeans(&data, n, dims, k, max_iter, seed).expect("fit failed");
    let fit_ns = t0.elapsed().as_nanos() as u64;
    print!(
        "lang=rust n={} dims={} k={} seed={} iterations={} inertia={}",
        n, dims, k, seed, m.iterations, m.inertia
    );
    for (i, value) in m.centroids.iter().enumerate() {
        print!(" c{}={}", i, value);
    }
    println!(" fit_ns={}", fit_ns);
}
