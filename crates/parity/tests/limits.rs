//! The loader refuses oversized and non-regular files before it reads them. A counting allocator
//! records the largest allocation each load asks for and refuses any over [`REFUSE_ABOVE`], so a
//! loader that reads first and checks later fails these tests without using the memory.
#![allow(unsafe_code)]

use std::alloc::{GlobalAlloc, Layout, System};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use parity::{LoadError, load_case};

const REFUSE_ABOVE: usize = 256 << 20;

struct Counting;

static LARGEST: AtomicUsize = AtomicUsize::new(0);

// SAFETY: forwards to `System` unchanged, or returns null, which `GlobalAlloc` allows.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        LARGEST.fetch_max(layout.size(), Ordering::Relaxed);
        if layout.size() > REFUSE_ABOVE {
            return std::ptr::null_mut();
        }
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        LARGEST.fetch_max(new_size, Ordering::Relaxed);
        if new_size > REFUSE_ABOVE {
            return std::ptr::null_mut();
        }
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static ALLOC: Counting = Counting;

// The largest-allocation counter is global, so loads that measure it run one at a time.
static SERIAL: Mutex<()> = Mutex::new(());

fn largest_allocation_during<T>(f: impl FnOnce() -> T) -> (T, usize) {
    let _guard = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    LARGEST.store(0, Ordering::Relaxed);
    let out = f();
    (out, LARGEST.load(Ordering::Relaxed))
}

fn case_dir(tag: &str, shape: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("parity-limits-{tag}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    let manifest = format!(
        r#"{{"format":"susie-golden","format_version":1,"case_id":"c","call":"f()","seed":null,
            "oracle":{{}},"inputs":{{"kind":"null"}},
            "output":{{"kind":"f64","shape":{shape},"file":"v0001.f64"}},"messages":[],"trace":[]}}"#
    );
    fs::write(dir.join("manifest.json"), manifest).unwrap();
    dir
}

fn sparse(path: &Path, len: u64) {
    fs::File::create(path).unwrap().set_len(len).unwrap();
}

// Loads `dir`, which must fail with a format error before any large allocation, and returns the
// error's message.
#[track_caller]
fn refused_before_reading(dir: &Path) -> String {
    let (result, largest) = largest_allocation_during(|| load_case(dir));
    let msg = match result {
        Err(LoadError::Format(msg)) => msg,
        other => panic!("expected a format error, got {other:?}"),
    };
    assert!(largest < 1 << 20, "asked for {largest} bytes");
    msg
}

#[test]
fn oversized_files_are_refused_before_any_allocation() {
    // A shape whose bytes exceed the leaf cap, with a sparse file of exactly that size.
    let over_cap = (parity::MAX_LEAF_BYTES / 8) + 1;
    let dir = case_dir("shape-over-cap", &format!("[{over_cap}]"));
    sparse(&dir.join("v0001.f64"), over_cap * 8);
    let msg = refused_before_reading(&dir);
    assert!(msg.contains("limit"), "{msg}");
    fs::remove_dir_all(&dir).unwrap();

    // A one-element shape with a sparse file that reports 5 GiB.
    let dir = case_dir("sparse-leaf", "[1]");
    sparse(&dir.join("v0001.f64"), 5 << 30);
    let msg = refused_before_reading(&dir);
    assert!(msg.contains("5368709120 bytes"), "{msg}");
    fs::remove_dir_all(&dir).unwrap();

    // A sparse manifest just over the manifest cap.
    let dir = case_dir("sparse-manifest", "[1]");
    sparse(&dir.join("manifest.json"), parity::MAX_MANIFEST_BYTES + 1);
    let msg = refused_before_reading(&dir);
    assert!(msg.contains("limit"), "{msg}");
    fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn a_leaf_with_the_wrong_size_is_refused_before_it_is_read() {
    let dir = case_dir("wrong-size", "[1]");
    sparse(&dir.join("v0001.f64"), 64 << 20);
    let msg = refused_before_reading(&dir);
    assert!(msg.contains("67108864 bytes"), "{msg}");
    fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn a_leaf_too_large_to_allocate_is_an_error_not_an_abort() {
    // Within the leaf cap and the right size, but over what the test allocator grants.
    let len = (REFUSE_ABOVE as u64 + 8) / 8;
    let dir = case_dir("refused-allocation", &format!("[{len}]"));
    sparse(&dir.join("v0001.f64"), len * 8);
    let (result, _) = largest_allocation_during(|| load_case(&dir));
    match result {
        Err(LoadError::Io { source, .. }) => {
            assert_eq!(source.kind(), std::io::ErrorKind::OutOfMemory, "{source}");
        }
        other => panic!("expected an out-of-memory error, got {other:?}"),
    }
    fs::remove_dir_all(&dir).unwrap();
}

#[cfg(unix)]
mod non_regular_files {
    use super::*;
    use std::os::unix::fs::symlink;
    use std::process::Command;
    use std::sync::mpsc;
    use std::time::Duration;

    // Loads on another thread, so a loader that blocks opening a pipe fails instead of hanging.
    fn load_within(dir: &Path, secs: u64) -> Result<parity::Case, LoadError> {
        let (tx, rx) = mpsc::channel();
        let dir = dir.to_path_buf();
        std::thread::spawn(move || {
            let _ = tx.send(load_case(&dir));
        });
        rx.recv_timeout(Duration::from_secs(secs))
            .expect("load_case returned within the timeout")
    }

    fn io_error(result: Result<parity::Case, LoadError>) -> String {
        match result {
            Err(e @ LoadError::Io { .. }) => e.to_string(),
            other => panic!("expected an io error, got {other:?}"),
        }
    }

    #[test]
    fn symlinked_leaves_and_manifests_are_refused() {
        let dir = case_dir("symlink-leaf", "[1]");
        let outside = dir.with_extension("outside.f64");
        fs::write(&outside, [0u8; 8]).unwrap();
        symlink(&outside, dir.join("v0001.f64")).unwrap();
        assert!(io_error(load_case(&dir)).contains("symbolic link"));

        fs::remove_file(dir.join("v0001.f64")).unwrap();
        fs::copy(&outside, dir.join("v0001.f64")).unwrap();
        assert!(load_case(&dir).is_ok(), "a regular leaf loads");

        let manifest = dir.join("manifest.json");
        let real = dir.with_extension("manifest.json");
        fs::rename(&manifest, &real).unwrap();
        symlink(&real, &manifest).unwrap();
        assert!(io_error(load_case(&dir)).contains("symbolic link"));

        fs::remove_dir_all(&dir).unwrap();
        fs::remove_file(outside).unwrap();
        fs::remove_file(real).unwrap();
    }

    #[test]
    fn pipes_and_directories_are_refused_without_blocking() {
        let dir = case_dir("fifo-leaf", "[1]");
        let leaf = dir.join("v0001.f64");
        let made = Command::new("mkfifo").arg(&leaf).status().unwrap();
        assert!(made.success(), "mkfifo {}", leaf.display());
        assert!(io_error(load_within(&dir, 10)).contains("not a regular file"));

        fs::remove_file(&leaf).unwrap();
        fs::create_dir(&leaf).unwrap();
        assert!(io_error(load_within(&dir, 10)).contains("not a regular file"));
        fs::remove_dir_all(&dir).unwrap();
    }

    // Renames a symlink and a pipe over the leaf and back while another thread reads it, so some
    // reads land between the type check and the open.
    #[test]
    fn a_leaf_swapped_after_its_check_is_never_followed_or_waited_on() {
        use parity::{DirSource, LeafSource};
        use std::sync::Arc;
        use std::sync::atomic::AtomicBool;
        use std::time::Instant;

        let dir = case_dir("swapped-leaf", "[1]");
        let leaf = dir.join("v0001.f64");
        let inside = 1.0f64.to_le_bytes();
        let outside = 7.0f64.to_le_bytes();
        let outside_file = dir.with_extension("swapped-outside.f64");
        fs::write(&outside_file, outside).unwrap();
        let (regular, link, pipe) = (dir.join("regular"), dir.join("link"), dir.join("pipe"));
        fs::write(&leaf, inside).unwrap();
        symlink(&outside_file, &link).unwrap();
        assert!(
            Command::new("mkfifo")
                .arg(&pipe)
                .status()
                .unwrap()
                .success()
        );

        let stop = Arc::new(AtomicBool::new(false));
        let swapper = {
            let (stop, leaf) = (stop.clone(), leaf.clone());
            std::thread::spawn(move || {
                while !stop.load(Ordering::Relaxed) {
                    for other in [&link, &pipe] {
                        fs::rename(&leaf, &regular).unwrap();
                        fs::rename(other, &leaf).unwrap();
                        fs::rename(&leaf, other).unwrap();
                        fs::rename(&regular, &leaf).unwrap();
                    }
                }
            })
        };
        let (tx, rx) = mpsc::channel();
        {
            let dir = dir.clone();
            std::thread::spawn(move || {
                let source = DirSource(dir);
                let (mut good, mut followed) = (0usize, 0usize);
                let start = Instant::now();
                while start.elapsed() < Duration::from_secs(1) {
                    match source.read("v0001.f64", 8) {
                        Ok(bytes) if bytes == inside => good += 1,
                        Ok(_) => followed += 1,
                        Err(_) => {}
                    }
                }
                let _ = tx.send((good, followed));
            });
        }
        let outcome = rx.recv_timeout(Duration::from_secs(10));
        stop.store(true, Ordering::Relaxed);
        let (good, followed) = outcome.expect("no read blocked on the pipe");
        swapper.join().unwrap();
        assert_eq!(followed, 0, "reads that followed the symlink");
        assert!(good > 0, "no read saw the regular leaf");
        fs::remove_dir_all(&dir).unwrap();
        fs::remove_file(outside_file).unwrap();
    }

    #[test]
    fn a_device_is_not_a_leaf_file() {
        use parity::{DirSource, LeafSource};
        let err = DirSource("/dev".into()).read("null", 8).unwrap_err();
        assert!(err.to_string().contains("not a regular file"), "{err}");
    }
}
