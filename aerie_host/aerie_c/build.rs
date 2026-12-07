//! The library's identity and abi number, fixed at build time: a C unit includes nothing of ours, so no header tree is embedded.
include!("../components/lowering/build_support.rs");

fn main() {
    write_build_facts(&PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap()));
}
