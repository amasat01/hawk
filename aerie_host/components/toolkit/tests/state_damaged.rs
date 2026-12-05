//! The damaged-product counter of the door's `state`: its own test binary because the counters are per process.
#![allow(clippy::unwrap_used, clippy::expect_used)] // test code: a panic is the failure
mod common;
use common::{fake_compiler, member, one_tool_table, output_of, scratch, unit};
use toolkit::{Env, Toolkit};

#[test]
fn a_damaged_build_product_is_counted_and_built_again() {
    let dir = scratch("damaged");
    let fake = fake_compiler(&dir, "fakecc");
    let env = Env::from_pairs(&[
        ("FAKE_CXX", fake.to_str().unwrap()),
        ("PATH", "/bin:/usr/bin"),
    ]);
    let tk = Toolkit::new(&one_tool_table("FAKE_CXX"), &[], env).unwrap();
    let count = |key: &str| member(&tk.state("stats", &dir).unwrap(), key).int();
    tk.state("reset", &dir).unwrap();
    let store = dir.join("s");
    let first = tk.build(&unit("u", "int x;"), &store).unwrap();
    let product = output_of(&first);
    let written = std::fs::read(&product).unwrap();
    std::fs::write(&product, &written[..written.len() / 2]).unwrap();
    let again = tk.build(&unit("u", "int x;"), &store).unwrap();
    assert_eq!(std::fs::read(output_of(&again)).unwrap(), written);
    assert_eq!(
        (
            count("hits"),
            count("misses"),
            count("tool_runs"),
            count("damaged")
        ),
        (0, 2, 2, 1)
    );
}
