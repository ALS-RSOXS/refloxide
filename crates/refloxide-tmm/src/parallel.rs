//! Thread pool selection that survives `fork`.

use std::process;
use std::sync::{Mutex, OnceLock};

use rayon::{ThreadPool, ThreadPoolBuilder};

/// Runs `f` where its parallel iterators have live threads.
///
/// That is rayon's global pool in the process that first used it. A forked
/// child (a PyTorch data-loading worker, a `multiprocessing` fork) inherits
/// that pool without its threads and would wait on it for ever, so there `f`
/// runs on a pool the child makes on first use.
///
/// # Panics
/// If the operating system refuses to start threads, as rayon does.
pub(crate) fn install<R: Send>(f: impl FnOnce() -> R + Send) -> R {
    static FIRST: OnceLock<u32> = OnceLock::new();
    static CHILD: Mutex<Option<(u32, &'static ThreadPool)>> = Mutex::new(None);
    let pid = process::id();
    if *FIRST.get_or_init(|| pid) == pid {
        return f();
    }
    let pool = {
        let mut child = CHILD.lock().unwrap_or_else(|e| e.into_inner());
        match *child {
            Some((owner, pool)) if owner == pid => pool,
            _ => {
                let pool = ThreadPoolBuilder::new()
                    .build()
                    .unwrap_or_else(|e| panic!("could not start threads: {e}"));
                // Never dropped: joining a pool inherited by a further fork
                // would block.
                let pool: &'static ThreadPool = Box::leak(Box::new(pool));
                *child = Some((pid, pool));
                pool
            }
        }
    };
    pool.install(f)
}
