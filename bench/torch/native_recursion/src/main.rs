//! Times `refloxide_tmm::kernel::solve_flat_recursive` on rayon.
//!
//! No Python entry runs the native recursion on rayon over points, so the
//! refloxide.torch evaluation takes that row from this harness.
//!
//! Usage: `native_recursion N_STACKS N_FILM N_Q REPEATS`. Values are drawn
//! with a fixed seed from the ranges of `bench/torch/reference.py::seeded_problem`
//! (a vacuum fronting, `N_FILM` uniaxial slabs, an isotropic backing, and the
//! shared grid `linspace(0.005, 0.25, N_Q)`), but not from the same generator,
//! so the values differ from the Python problems. Prints one JSON line,
//! `{"seconds_median": ..., "peak_bytes": ...}`: the median wall time of
//! `REPEATS` runs after one warm-up, and the peak resident memory above the
//! value after input creation.

use std::process::ExitCode;
use std::time::Instant;

use num_complex::Complex;
use refloxide_core::{wavenumber, LayerCoeffs};
use refloxide_tmm::kernel::solve_flat_recursive;

const SEED: u64 = 0;

/// SplitMix64, enough for reproducible benchmark inputs without a `rand` dependency.
struct SplitMix(u64);

impl SplitMix {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform in `[lo, hi)`.
    fn uniform(&mut self, lo: f64, hi: f64) -> f64 {
        let unit = (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64;
        lo + (hi - lo) * unit
    }
}

/// `chi = conj(-2 * (delta + i beta))`, the packing of `refloxide_core::layer_coeffs`.
fn chi(n: Complex<f64>) -> Complex<f64> {
    (n * -2.0).conj()
}

/// Peak resident set size of this process so far, in bytes.
fn max_rss_bytes() -> Option<u64> {
    let mut usage = std::mem::MaybeUninit::<libc::rusage>::zeroed();
    // SAFETY: `getrusage` only writes into the provided, properly sized struct.
    let status = unsafe { libc::getrusage(libc::RUSAGE_SELF, usage.as_mut_ptr()) };
    if status != 0 {
        return None;
    }
    // SAFETY: `getrusage` returned 0, so the struct is initialised.
    let max_rss = u64::try_from(unsafe { usage.assume_init() }.ru_maxrss).ok()?;
    // `ru_maxrss` is in bytes on macOS and in kilobytes on Linux.
    Some(if cfg!(target_os = "macos") {
        max_rss
    } else {
        max_rss * 1024
    })
}

fn parse_args() -> Result<[usize; 4], String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let usage = "usage: native_recursion N_STACKS N_FILM N_Q REPEATS";
    let [stacks, film, n_q, repeats] = args.as_slice() else {
        return Err(usage.to_string());
    };
    let mut out = [0usize; 4];
    for (slot, text) in out.iter_mut().zip([stacks, film, n_q, repeats]) {
        *slot = text
            .parse()
            .map_err(|err| format!("{usage}: bad value {text:?}: {err}"))?;
    }
    if out[2] < 2 || out[3] == 0 {
        return Err(format!("{usage}: N_Q must be >= 2 and REPEATS >= 1"));
    }
    Ok(out)
}

fn run() -> Result<String, String> {
    let [n_stacks, n_film, n_q, repeats] = parse_args()?;
    let n_layers = n_film + 2;
    let mut rng = SplitMix(SEED);
    let vacuum = LayerCoeffs {
        chi_o: Complex::new(0.0, 0.0),
        chi_e: Complex::new(0.0, 0.0),
        thickness: 0.0,
        sigma: 0.0,
    };
    let mut layers = Vec::with_capacity(n_stacks * n_layers);
    for _ in 0..n_stacks {
        layers.push(vacuum);
        for j in 1..n_layers {
            let n_o = Complex::new(rng.uniform(1e-4, 5e-3), rng.uniform(1e-5, 3e-3));
            let mut n_e = Complex::new(rng.uniform(1e-4, 5e-3), rng.uniform(1e-5, 3e-3));
            let backing = j == n_layers - 1;
            if backing {
                n_e = n_o;
            }
            let thickness = if backing {
                0.0
            } else {
                rng.uniform(10.0, 200.0)
            };
            layers.push(LayerCoeffs {
                chi_o: chi(n_o),
                chi_e: chi(n_e),
                thickness,
                sigma: rng.uniform(0.0, 5.0),
            });
        }
    }
    let k0: Vec<f64> = (0..n_stacks)
        .map(|_| wavenumber(rng.uniform(250.0, 290.0)))
        .collect();
    let q: Vec<f64> = (0..n_q)
        .map(|i| 0.005 + (0.25 - 0.005) * i as f64 / (n_q - 1) as f64)
        .collect();

    let baseline = max_rss_bytes().ok_or("getrusage failed")?;
    let solve =
        || solve_flat_recursive::<f64>(&q, &k0, &layers, n_layers, true).map_err(|e| e.to_string());
    let warm = solve()?;
    if warm.len() != n_stacks * n_q {
        return Err(format!(
            "expected {} results, got {}",
            n_stacks * n_q,
            warm.len()
        ));
    }
    drop(warm);
    let mut seconds = Vec::with_capacity(repeats);
    for _ in 0..repeats {
        let start = Instant::now();
        let out = solve()?;
        seconds.push(start.elapsed().as_secs_f64());
        drop(out);
    }
    let peak = max_rss_bytes().ok_or("getrusage failed")?;
    seconds.sort_by(f64::total_cmp);
    let mid = seconds.len() / 2;
    let median = if seconds.len() % 2 == 1 {
        seconds[mid]
    } else {
        0.5 * (seconds[mid - 1] + seconds[mid])
    };
    Ok(format!(
        "{{\"seconds_median\": {median:e}, \"peak_bytes\": {}}}",
        peak.saturating_sub(baseline)
    ))
}

fn main() -> ExitCode {
    match run() {
        Ok(line) => {
            println!("{line}");
            ExitCode::SUCCESS
        }
        Err(err) => {
            eprintln!("{err}");
            ExitCode::FAILURE
        }
    }
}
