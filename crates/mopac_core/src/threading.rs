//! Universal CPU Threading and Parallel Pool Abstraction.
//!
//! Licensed under the Apache License, Version 2.0 (the "License").
//! Provides architecture-agnostic execution controls for multi-core parallelism,
//! supporting bounded thread pools, fallback to strict single-core execution,
//! and dynamic work-stealing across homogeneous and heterogeneous CPU topologies.

use rayon::ThreadPoolBuilder;
use rayon::prelude::*;

/// CPU architecture, runtime SIMD capability, and Rayon concurrency diagnostics.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CpuHardwareInfo {
    pub arch: &'static str,
    pub os: &'static str,
    pub logical_cpus: usize,
    pub active_rayon_threads: usize,
    pub avx2: bool,
    pub fma: bool,
    pub avx512f: bool,
    pub neon: bool,
}

impl CpuHardwareInfo {
    /// Return a human-readable list of detected runtime SIMD instruction sets.
    pub fn simd_features(&self) -> Vec<&'static str> {
        let mut features = Vec::new();
        if self.avx512f {
            features.push("AVX-512F");
        }
        if self.avx2 {
            features.push("AVX2");
        }
        if self.fma {
            features.push("FMA");
        }
        if self.neon {
            features.push("NEON");
        }
        features
    }
}

/// Detect runtime CPU SIMD capabilities and active Rayon thread count.
pub fn cpu_hardware_info() -> CpuHardwareInfo {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    let (avx2, fma, avx512f) = (
        std::is_x86_feature_detected!("avx2"),
        std::is_x86_feature_detected!("fma"),
        std::is_x86_feature_detected!("avx512f"),
    );
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    let (avx2, fma, avx512f) = (false, false, false);

    #[cfg(target_arch = "aarch64")]
    let neon = std::arch::is_aarch64_feature_detected!("neon");
    #[cfg(not(target_arch = "aarch64"))]
    let neon = false;

    let logical_cpus = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);

    CpuHardwareInfo {
        arch: std::env::consts::ARCH,
        os: std::env::consts::OS,
        logical_cpus,
        active_rayon_threads: current_thread_count(),
        avx2,
        fma,
        avx512f,
        neon,
    }
}

/// Select `faer` parallelism respecting single-thread inner worker contexts.
#[inline(always)]
pub fn faer_par(dim: usize, threshold: usize) -> faer::Par {
    if dim >= threshold && rayon::current_num_threads() > 1 {
        faer::Par::rayon(0)
    } else {
        faer::Par::Seq
    }
}

/// Execute `f` across `items` in parallel while pinning each outer worker thread to a
/// dedicated 1-thread inner Rayon pool, avoiding nested thread-pool contention.
pub fn run_batch_with_single_thread_workers<T, R, F>(
    items: &[T],
    n_workers: Option<usize>,
    f: F,
) -> Vec<R>
where
    T: Sync,
    R: Send,
    F: Fn(&T) -> R + Sync,
{
    if items.is_empty() {
        return Vec::new();
    }
    if n_workers == Some(1) || items.len() == 1 {
        return run_with_thread_pool(Some(1), || items.iter().map(&f).collect());
    }
    run_with_thread_pool(n_workers, || {
        items
            .par_iter()
            .map_init(
                || {
                    ThreadPoolBuilder::new()
                        .num_threads(1)
                        .thread_name(|idx| format!("mopac-batch-inner-{}", idx))
                        .build()
                        .expect("Failed to initialize 1-thread batch worker pool")
                },
                |inner_pool, item| inner_pool.install(|| f(item)),
            )
            .collect()
    })
}

/// Executes a closure within a bounded Rayon thread pool if `n_threads` is specified,
/// or within the ambient global pool if `n_threads` is `None` or `Some(0)`.
///
/// - `n_threads = Some(1)`: guarantees strict single-threaded sequential execution (zero thread spawning overhead,
///   deterministic profiling, and safe embedding in nested multiprocessing environments).
/// - `n_threads = Some(k)` (k > 1): bounds execution to exactly `k` worker threads, respecting
///   cgroup quotas, HPC SLURM job allocations, and multi-tenant constraints.
/// - `n_threads = None`: defaults to full hardware concurrency (`std::thread::available_parallelism()`)
///   or the process environment variable `RAYON_NUM_THREADS`.
pub fn run_with_thread_pool<F, R>(n_threads: Option<usize>, f: F) -> R
where
    F: FnOnce() -> R + Send,
    R: Send,
{
    match n_threads {
        Some(n) if n > 0 => {
            if rayon::current_num_threads() == n {
                f()
            } else {
                let pool = ThreadPoolBuilder::new()
                    .num_threads(n)
                    .thread_name(|idx| format!("mopac-worker-{}", idx))
                    .build()
                    .expect("Failed to initialize bounded MOPAC thread pool");
                pool.install(f)
            }
        }
        _ => f(),
    }
}

/// Returns the number of worker threads currently active in the current Rayon execution context.
pub fn current_thread_count() -> usize {
    rayon::current_num_threads()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_single_threaded_fallback_bound() {
        let threads_observed = run_with_thread_pool(Some(1), || {
            let active_threads = current_thread_count();
            let sum: usize = (0..1000).into_par_iter().map(|i| i % 2).sum();
            assert_eq!(sum, 500);
            active_threads
        });
        assert_eq!(threads_observed, 1);
    }

    #[test]
    fn test_bounded_thread_pool() {
        let threads_observed = run_with_thread_pool(Some(2), || {
            let active_threads = current_thread_count();
            let sum: usize = (0..1000).into_par_iter().map(|i| i * 2).sum();
            assert_eq!(sum, 999000);
            active_threads
        });
        assert_eq!(threads_observed, 2);
    }

    #[test]
    fn test_batch_workers_isolate_inner_threads_to_one() {
        let items = [1usize, 2, 3, 4];
        let observed =
            run_batch_with_single_thread_workers(&items, Some(2), |&x| (x, current_thread_count()));
        assert_eq!(observed.len(), 4);
        for (idx, &(x, inner_threads)) in observed.iter().enumerate() {
            assert_eq!(x, idx + 1);
            assert_eq!(inner_threads, 1);
        }
    }
}
