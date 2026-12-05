//! The derived units of a recordable kernel (the taping twin and the reverse unit of a step, answered in one table with it): the
//! records they state for the slots they link to, against the runtime owner's own hand-stated records of the same kernels
//! (`eagle/door/test/derived/*_meta.c` in the runtime's tree, which `AERIE_EAGLE_SRC` names), and the meta compiled as C and as C++17.
//! Without the tree each test says so and skips.
mod common;
mod typed;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Command;

/// The members that tell two records apart, as `member=value` words; the pointers are left out.
const MEMBERS: [&str; 9] = [
    "slot",
    "of_slot",
    "what",
    "form",
    "reduced",
    "role",
    "tape_on_slot",
    "fused_steps_slot",
    "n_links",
];

/// The derived, taped and link records of a meta source, each as its member words, counted.
fn records(text: &str) -> BTreeMap<String, usize> {
    let mut out = BTreeMap::new();
    for line in text.lines() {
        let Some(rest) = line.strip_prefix("static const struct ") else {
            continue;
        };
        let kind = rest.split(' ').next().unwrap_or("");
        if !["eg_unit_derived", "eg_unit_taped", "eg_unit_link"].contains(&kind) {
            continue;
        }
        let mut words = vec![kind.to_string()];
        for member in MEMBERS {
            if let Some(at) = line.find(&format!("M({member}, ")) {
                let value = line[at + member.len() + 4..]
                    .split(')')
                    .next()
                    .unwrap_or("");
                words.push(format!("{member}={value}"));
            }
        }
        *out.entry(words.join(" ")).or_insert(0) += 1;
    }
    out
}

/// What the two sources hold that the other does not: (the runtime's only, the library's only), sorted.
fn differences(oracle: &str, ours: &str) -> (Vec<String>, Vec<String>) {
    let (a, b) = (records(oracle), records(ours));
    let only = |x: &BTreeMap<String, usize>, y: &BTreeMap<String, usize>| {
        let mut out = vec![];
        for (record, n) in x {
            for _ in 0..n.saturating_sub(*y.get(record).unwrap_or(&0)) {
                out.push(record.clone());
            }
        }
        out.sort();
        out
    };
    (only(&a, &b), only(&b, &a))
}

/// The meta source of the line `name` of the fixture and the include root of the runtime's door headers, which is none (with a line
/// saying so) when `AERIE_EAGLE_SRC` is not set.
fn lowered(name: &str) -> Option<(String, PathBuf)> {
    let Some(door) = std::env::var_os("AERIE_EAGLE_SRC").map(PathBuf::from) else {
        common::skipped(Some("AERIE_EAGLE_SRC"), "AERIE_EAGLE_SRC is not set");
        return None;
    };
    let call = typed::calls().into_iter().find(|c| c.name == name).unwrap();
    Some((typed::lowered(&call, &[], false).meta_source, door))
}

/// The meta source `source` compiles as C and as C++17 against the headers under `door`.
fn compiles(source: &str, door: &Path, name: &str) {
    let dir = std::env::temp_dir().join(format!("aerie_derived_records_{name}"));
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("meta.c");
    std::fs::write(&file, source).unwrap();
    let include = door.to_str().unwrap();
    let as_c = Command::new("cc")
        .args(["-std=c11", "-I", include, "-c"])
        .arg(&file)
        .arg("-o")
        .arg(dir.join("meta_c.o"))
        .output()
        .unwrap();
    let as_cc = Command::new("c++")
        .args(["-std=c++17", "-I", include, "-c", "-x", "c++"])
        .arg(&file)
        .arg("-o")
        .arg(dir.join("meta_cc.o"))
        .output()
        .unwrap();
    for built in [as_c, as_cc] {
        assert!(
            built.status.success(),
            "{}",
            String::from_utf8_lossy(&built.stderr)
        );
    }
}

/// The records of the runtime's file `oracle` against the library's for the line `name`.
fn agree(name: &str, oracle: &str) {
    let Some((ours, door)) = lowered(name) else {
        return;
    };
    let held = std::fs::read_to_string(door.join("eagle/door/test/derived").join(oracle)).unwrap();
    let (only_theirs, only_ours) = differences(&held, &ours);
    assert_eq!(
        (only_theirs, only_ours),
        (vec![], vec![]),
        "{name} against {oracle}"
    );
    compiles(&ours, &door, name);
}

#[test]
fn the_derived_records_of_a_recordable_pendulum_are_the_runtime_owners() {
    agree("pend_recorded_host", "rr_pend_meta.c");
}

#[test]
fn the_derived_records_of_a_recordable_kernel_with_a_time_step_are_the_runtime_owners() {
    agree("timed_recorded_host", "timed_meta.c");
}
