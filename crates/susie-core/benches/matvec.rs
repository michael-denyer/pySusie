//! `XtX %*% v` at p = 5000, the dominant product on the RSS path: the reference column sweep
//! against the register-blocked kernel on 1, 4 and 8 threads, and `dgemv_t` for comparison.
//!
//!   cargo bench -p susie-core --bench matvec [-- <p> <rounds> <runs per round>]
//!
//! Rounds interleave the kernels so load from other processes spreads across all of them.
//! Prints the minimum and median per kernel over every run, in milliseconds.

use std::hint::black_box;
use std::time::Instant;

use susie_core::rmath::blas;
use susie_core::rmath::mat::MatRef;
use susie_core::rmath::profile::Binary64 as Unfused;

fn main() {
    let args: Vec<usize> = std::env::args()
        .skip(1)
        .filter_map(|a| a.parse().ok())
        .collect();
    let p = args.first().copied().unwrap_or(5000);
    let rounds = args.get(1).copied().unwrap_or(7);
    let runs = args.get(2).copied().unwrap_or(5);

    let mut seed = 1u64;
    let mut next = || {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (seed >> 11) as f64 / (1u64 << 53) as f64 - 0.5
    };
    let a: Vec<f64> = (0..p * p).map(|_| next()).collect();
    let v: Vec<f64> = (0..p).map(|_| next()).collect();
    let a = MatRef::new(p, p, &a).unwrap();
    let mut y = vec![0.0; p];

    type Kernel<'a> = (&'a str, Box<dyn Fn(&mut [f64]) + 'a>);
    let kernels: Vec<Kernel> = vec![
        (
            "dgemv_n reference loop",
            Box::new(|y| blas::dgemv_n_reference::<Unfused>(a, &v, y)),
        ),
        (
            "dgemv_n blocked, 1 thread",
            Box::new(|y| blas::dgemv_n::<Unfused>(a, &v, y, 1)),
        ),
        (
            "dgemv_n blocked, 4 threads",
            Box::new(|y| blas::dgemv_n::<Unfused>(a, &v, y, 4)),
        ),
        (
            "dgemv_n blocked, 8 threads",
            Box::new(|y| blas::dgemv_n::<Unfused>(a, &v, y, 8)),
        ),
        (
            "dgemv_t, 1 thread",
            Box::new(|y| blas::dgemv_t::<Unfused>(a, &v, y, 1)),
        ),
        (
            "dgemv_t, 8 threads",
            Box::new(|y| blas::dgemv_t::<Unfused>(a, &v, y, 8)),
        ),
    ];
    let mut times: Vec<Vec<f64>> = vec![Vec::new(); kernels.len()];
    for _ in 0..rounds {
        for (k, (_, f)) in kernels.iter().enumerate() {
            for _ in 0..runs {
                let t = Instant::now();
                f(black_box(&mut y));
                times[k].push(t.elapsed().as_secs_f64() * 1e3);
            }
        }
    }
    let gb = (p * p * 8) as f64 / 1e9;
    println!("p = {p}, {rounds} rounds of {runs} runs, matrix {gb:.3} GB");
    for ((name, _), t) in kernels.iter().zip(&mut times) {
        t.sort_by(f64::total_cmp);
        let (min, median) = (t[0], t[t.len() / 2]);
        println!(
            "{name:<28} min {min:>8.3} ms  median {median:>8.3} ms  ({:.1} GB/s at min)",
            gb / (min / 1e3)
        );
    }
}
