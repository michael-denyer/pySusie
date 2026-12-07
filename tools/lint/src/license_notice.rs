//! Lint `license-notice`: `LICENSE` is the GPL v2 text and `NOTICE` keeps susieR's copyright.
//!
//! The port is GPL-2.0-or-later. susieR is BSD-3-Clause, and that license only allows redistribution
//! while its copyright notice stays. Dropping the line from `NOTICE` is a licence violation, so a
//! change that does so fails here.

use crate::{Repo, Violation};

pub const NAME: &str = "license-notice";

/// susieR's copyright line, as `NOTICE` must keep it. Whitespace is compared after collapsing.
pub const SUSIER_COPYRIGHT: &str = "Copyright (c) 2017-2022, Gao Wang, Peter Carbonetto, Yuxin Zou, Kaiqian Zhang, Matthew Stephens";

fn collapse(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

pub fn check(repo: &Repo) -> Vec<Violation> {
    let mut out = Vec::new();
    match repo.read("LICENSE") {
        None => out.push(Violation::new(
            NAME,
            "LICENSE",
            0,
            "missing; the port is GPL-2.0-or-later and must ship the licence text",
        )),
        Some(text) => {
            let text = collapse(&text);
            if !text.contains("GNU GENERAL PUBLIC LICENSE Version 2") {
                out.push(Violation::new(
                    NAME,
                    "LICENSE",
                    0,
                    "is not the GNU General Public License, version 2 text",
                ));
            }
        }
    }
    match repo.read("NOTICE") {
        None => out.push(Violation::new(
            NAME,
            "NOTICE",
            0,
            "missing; it must keep susieR's BSD-3-Clause copyright notice",
        )),
        Some(text) => {
            if !collapse(&text).contains(SUSIER_COPYRIGHT) {
                out.push(Violation::new(
                    NAME,
                    "NOTICE",
                    0,
                    format!("lost susieR's copyright line `{SUSIER_COPYRIGHT}`; BSD-3-Clause requires it to stay"),
                ));
            }
        }
    }
    out
}
