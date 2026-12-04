//! What the replay tools and their tests share: the folders of the two libraries' shipped data documents. The tools link both
//! libraries as plain crates and send each request to the library of its target.
use aerie_lowering::Backend;
use aether_writers::contract::types::Target;

/// The data documents of the cpu library.
pub const CPU_FACTS: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../aerie_cpu/facts");
/// The data documents of the cuda library.
pub const CUDA_FACTS: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../aerie_cuda/facts");

/// The entry table of the library that serves `target`.
pub fn table_of(target: Target) -> &'static aerie_lowering::door::AerieV1 {
    match target {
        Target::Host => aerie_cpu_lib::table(),
        Target::Device => aerie_cuda_lib::table(),
    }
}

/// The data documents of the library that serves `target`.
pub fn facts_of(target: Target) -> &'static str {
    match target {
        Target::Host => CPU_FACTS,
        Target::Device => CUDA_FACTS,
    }
}

/// Every document a caller may replace, of both libraries.
pub const ALL_CARDS: &[&str] = &[
    "build.json",
    "arm.json",
    "x86.json",
    "cuda_build.json",
    "cuda.json",
];

/// The shipped documents of both libraries in one directory, made once per process in the temporary folder.
pub fn merged_facts() -> std::path::PathBuf {
    /// The merged directory.
    static MERGED: std::sync::OnceLock<std::path::PathBuf> = std::sync::OnceLock::new();
    MERGED
        .get_or_init(|| {
            let dir =
                std::env::temp_dir().join(format!("aerie_replay_facts_{}", std::process::id()));
            std::fs::create_dir_all(&dir).unwrap();
            for from in [CPU_FACTS, CUDA_FACTS] {
                for file in std::fs::read_dir(from).unwrap() {
                    let file = file.unwrap().path();
                    std::fs::copy(&file, dir.join(file.file_name().unwrap())).unwrap();
                }
            }
            dir
        })
        .clone()
}

/// The facts answer of the library that serves the target named `host` or `cuda` for the stated machine record `stated` (its
/// `cards` member included); any other name is refused. The device library has no probe, so `probe` is the host's alone.
pub fn answer_named(
    dir: &std::path::Path,
    target: &str,
    compiler: &str,
    probe: &aerie_cpu_lib::host_state::Probe,
    stated: &str,
) -> Result<String, aerie_lowering::facts::Failed> {
    use aerie_lowering::facts::{answer, split_stated, Failed};
    let (record, docs) = split_stated(stated)?;
    match target {
        "host" => {
            let stated = aerie_cpu_lib::host_state::read_stated(&record)?;
            answer(dir, &aerie_cpu_lib::Cpu, compiler, &docs, probe, &stated)
        }
        "cuda" => {
            let stated = aerie_cuda_lib::device_state::read_stated(&record)?;
            answer(dir, &aerie_cuda_lib::Cuda, compiler, &docs, &(), &stated)
        }
        other => Err(Failed::Bad(format!("no facts for the target {other}"))),
    }
}

/// The facts answer of the host library for a compiler identity, the probe and the stated machine, under the library's own documents.
pub fn answer_host(
    dir: &std::path::Path,
    compiler: &str,
    probe: &aerie_cpu_lib::host_state::Probe,
    stated: &aerie_cpu_lib::host_state::Stated,
) -> Result<String, aerie_lowering::facts::Failed> {
    aerie_lowering::facts::answer(dir, &aerie_cpu_lib::Cpu, compiler, &[], probe, stated)
}

/// The stated host machine of the JSON record `text`, as a caller of the facts entry states it.
pub fn host_stated(
    text: &str,
) -> Result<aerie_cpu_lib::host_state::Stated, aerie_lowering::facts::Failed> {
    let (record, _) = aerie_lowering::facts::split_stated(text)?;
    aerie_cpu_lib::host_state::read_stated(&record)
}

/// The stated device machine of the JSON record `text`, as a caller of the facts entry states it.
pub fn device_stated(
    text: &str,
) -> Result<aerie_cuda_lib::device_state::Stated, aerie_lowering::facts::Failed> {
    let (record, _) = aerie_lowering::facts::split_stated(text)?;
    aerie_cuda_lib::device_state::read_stated(&record)
}

/// The facts answer of the device library for a compiler identity and the stated machine, under the library's own documents.
pub fn answer_device(
    dir: &std::path::Path,
    compiler: &str,
    stated: &aerie_cuda_lib::device_state::Stated,
) -> Result<String, aerie_lowering::facts::Failed> {
    aerie_lowering::facts::answer(dir, &aerie_cuda_lib::Cuda, compiler, &[], &(), stated)
}

/// The text of the shipped document `name`, from the library that ships it.
pub fn shipped_card_named(
    dir: &std::path::Path,
    name: &str,
) -> Result<String, aerie_lowering::facts::Failed> {
    use aerie_lowering::facts::shipped_card;
    match aerie_cuda_lib::Cuda.card_names().contains(&name) {
        true => shipped_card(&aerie_cuda_lib::Cuda, dir, name),
        false => shipped_card(&aerie_cpu_lib::Cpu, dir, name),
    }
}
