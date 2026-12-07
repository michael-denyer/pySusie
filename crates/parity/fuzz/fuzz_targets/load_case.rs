#![no_main]

// Input layout: `parity::unpack_bundle`'s, which `make_seed.py` writes from a case directory.
// The loader must return Ok or Err for any input, never panic, and a loaded case must compare
// equal to itself, also with verbose progress lines dropped, and differ from a copy with one
// changed message.
use libfuzzer_sys::fuzz_target;
use parity::{CompareOptions, Message, MessageClass, compare_cases, parse_case, unpack_bundle};

fuzz_target!(|data: &[u8]| {
    let (manifest, source) = unpack_bundle(data);
    if let Ok(case) = parse_case(&manifest, &source) {
        let options = CompareOptions::default();
        assert!(compare_cases(&case, &case, &options).passed);
        let dropping = CompareOptions {
            ignore_verbose_progress: true,
            ..CompareOptions::default()
        };
        assert!(compare_cases(&case, &case, &dropping).passed);
        let mut changed = case.clone();
        changed.messages.push(Message {
            class: MessageClass::Warning,
            text: String::new(),
        });
        assert!(!compare_cases(&case, &changed, &options).passed);
    }
});
