mod common;

use common::{Tree, paths};
use susie_lint::license_notice::check;

const LICENSE: &str =
    "                    GNU GENERAL PUBLIC LICENSE\n                       Version 2, June 1991\n";
const NOTICE: &str = "susie-rs is licensed under the GPL.\n\nCopyright (c) 2017-2022, Gao Wang, Peter Carbonetto, Yuxin Zou, Kaiqian Zhang, Matthew Stephens\n";

#[test]
fn passes_with_the_gpl_text_and_susier_s_copyright_line() {
    let tree = Tree::new().file("LICENSE", LICENSE).file("NOTICE", NOTICE);
    assert!(check(&tree.repo()).is_empty());
}

#[test]
fn passes_when_the_copyright_line_is_wrapped() {
    let wrapped = "Copyright (c) 2017-2022, Gao Wang, Peter Carbonetto, Yuxin Zou,\nKaiqian Zhang, Matthew Stephens\n";
    let tree = Tree::new().file("LICENSE", LICENSE).file("NOTICE", wrapped);
    assert!(check(&tree.repo()).is_empty());
}

#[test]
fn fires_when_license_is_missing() {
    let tree = Tree::new().file("NOTICE", NOTICE);
    assert_eq!(paths(&check(&tree.repo())), vec!["LICENSE"]);
}

#[test]
fn fires_when_license_is_not_gpl_v2() {
    let tree = Tree::new()
        .file("LICENSE", "MIT License\n")
        .file("NOTICE", NOTICE);
    assert_eq!(paths(&check(&tree.repo())), vec!["LICENSE"]);
}

#[test]
fn fires_when_notice_is_missing() {
    let tree = Tree::new().file("LICENSE", LICENSE);
    assert_eq!(paths(&check(&tree.repo())), vec!["NOTICE"]);
}

#[test]
fn fires_when_notice_drops_the_copyright_line() {
    let tree = Tree::new()
        .file("LICENSE", LICENSE)
        .file("NOTICE", "susie-rs is licensed under the GPL.\n");
    assert_eq!(paths(&check(&tree.repo())), vec!["NOTICE"]);
}

#[test]
fn fires_when_notice_drops_one_author() {
    let notice = "Copyright (c) 2017-2022, Gao Wang, Peter Carbonetto, Yuxin Zou, Kaiqian Zhang\n";
    let tree = Tree::new().file("LICENSE", LICENSE).file("NOTICE", notice);
    assert_eq!(paths(&check(&tree.repo())), vec!["NOTICE"]);
}
