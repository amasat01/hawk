//! The raise entry of the door: C++ kernel bodies are raised into the IR with the compiler, the trace headers and the recording
//! archive the library itself holds. The caller states only what the author's build states (the entry file, the kernels, the roots,
//! the include folders, the definitions, the language standard, response files and the output folder); a request that names a
//! compiler, a trace header folder, an IR folder or a link argument is refused by name.
use crate::backend::Backend;
use crate::tool::{parse, refuse, text};
use aether_raise::pipeline::{run, Document};
use aether_raise::request::{expand_response, parse as read_request};
use aether_raise::RaiseError;
use aether_writers::contract::Json;
use rcore::json::J;
use std::path::{Path, PathBuf};
use toolkit::{wire, Kind};

/// The members of the request, by what each states.
const AUTHOR_MEMBERS: [&str; 8] = [
    "entry",
    "kernels",
    "roots",
    "include",
    "define",
    "std",
    "response_files",
    "out",
];
/// The request members and the response-file flags the library supplies itself: naming one is refused.
const LIBRARY_SUPPLIED: [(&str, &str); 5] = [
    ("cxx", "--cxx"),
    ("compiler", "--cxx"),
    ("trace_include", "--trace-include"),
    ("ir", "--ir"),
    ("link", "--link"),
];
/// The link arguments the recording archive needs beyond the C++ runtime on a system that does not fold them into it.
#[cfg(not(target_os = "macos"))]
const ARCHIVE_LINK: [&str; 3] = ["-lpthread", "-ldl", "-lm"];
/// The recording archive needs nothing beyond the C++ runtime here.
#[cfg(target_os = "macos")]
const ARCHIVE_LINK: [&str; 0] = [];

/// The refusal of a step of the raise: the step and what failed, as the driver words them.
fn failed(error: RaiseError) -> toolkit::Refusal {
    toolkit::Refusal::new(
        Kind::ToolFailed,
        format!("{}: {}", error.step, error.message),
    )
}

/// The refusal of a request that names what the library supplies.
fn supplied(name: &str) -> toolkit::Refusal {
    refuse(format!(
        "the request names {name}, which the library supplies itself: state the author's build only"
    ))
}

/// The strings of the array member `key` of `record`; a member that is not an array of strings is refused by name.
fn strings(record: &Json, key: &str) -> Result<Vec<String>, toolkit::Refusal> {
    let Some(member) = record.get(key) else {
        return Ok(vec![]);
    };
    let Json::Arr(items) = member else {
        return Err(refuse(format!("{key} must be a list of texts")));
    };
    items
        .iter()
        .map(|item| {
            item.str()
                .map(str::to_string)
                .ok_or_else(|| refuse(format!("{key} must be a list of texts")))
        })
        .collect()
}

/// The command-line arguments the author-side members of `request` stand for, response files first.
fn author_arguments(request: &Json) -> Result<Vec<String>, toolkit::Refusal> {
    let Json::Obj(members) = request else {
        return Err(refuse("the request must be a JSON object"));
    };
    for (key, _) in members {
        if LIBRARY_SUPPLIED.iter().any(|(member, _)| member == key) {
            return Err(supplied(key));
        }
        if !AUTHOR_MEMBERS.contains(&key.as_str()) {
            return Err(refuse(format!(
                "the member {key:?} is not one of: {}",
                AUTHOR_MEMBERS.join(", ")
            )));
        }
    }
    let mut arguments: Vec<String> = strings(request, "response_files")?
        .into_iter()
        .map(|file| format!("@{file}"))
        .collect();
    if let Some(entry) = text(request, "entry") {
        arguments.extend(["--entry".into(), entry.into()]);
    }
    let kernels = strings(request, "kernels")?;
    if !kernels.is_empty() {
        arguments.push("--kernel".into());
        arguments.extend(kernels);
    }
    let roots = strings(request, "roots")?;
    if !roots.is_empty() {
        arguments.push("--root".into());
        arguments.extend(roots);
    }
    arguments.extend(
        strings(request, "include")?
            .iter()
            .map(|d| format!("-I{d}")),
    );
    arguments.extend(strings(request, "define")?.iter().map(|d| format!("-D{d}")));
    if let Some(standard) = text(request, "std") {
        arguments.extend(["--std".into(), standard.into()]);
    }
    Ok(arguments)
}

/// The library's own half of the request: its host C++ compiler (found by the rules its build of host units uses), the folder of
/// its trace headers and the folder of the IR with its recording archive (both written under `out` from the trees it embeds).
fn library_arguments<B: Backend>(
    backend: &B,
    tool: &str,
    out: &Path,
) -> Result<Vec<String>, toolkit::Refusal> {
    let toolkit = backend.toolkit()?;
    let compiler = toolkit.tool_path(tool)?;
    let shown = |path: PathBuf| path.display().to_string();
    let mut arguments = vec![
        "--cxx".to_string(),
        shown(compiler),
        "--trace-include".to_string(),
        shown(toolkit.serve_tree("aether", out)?),
        "--ir".to_string(),
        shown(toolkit.serve_tree("ir", out)?),
    ];
    for argument in ARCHIVE_LINK {
        arguments.extend(["--link".to_string(), argument.to_string()]);
    }
    Ok(arguments)
}

/// The answer: per kernel, in the order asked, its name, its IR document and its plane report.
fn answer(documents: &[Document]) -> String {
    let kernels = documents
        .iter()
        .map(|document| {
            wire::obj(vec![
                ("name", wire::s(&document.kernel)),
                ("ir", wire::s(&document.ir)),
                ("planes", wire::s(&document.planes)),
            ])
        })
        .collect();
    wire::render(&wire::obj(vec![("kernels", J::Arr(kernels))]))
}

/// Raises the kernels `request` names (JSON, see the members of [`AUTHOR_MEMBERS`]; `out` is required and is where the raise works
/// and where the embedded trees are written) and answers `{"kernels": [{"name", "ir", "planes"}, ...]}`.
///
/// # Errors
/// Refuses a request that is not JSON, names a member outside the author's, or names what the library supplies (also through a
/// response file); a library that states no host C++ compiler or a machine without one; and the first step of the raise that fails.
pub fn raise<B: Backend>(backend: &B, request: &str) -> Result<String, toolkit::Refusal> {
    let tool = backend.host_compiler().ok_or_else(|| {
        refuse(format!(
            "the library {} states no host C++ compiler in its facts; raise with a library that does",
            backend.name().to_string_lossy()
        ))
    })?;
    let asked = parse("the raise request", request)?;
    let mut arguments = expand_response(&author_arguments(&asked)?).map_err(failed)?;
    if let Some((member, _)) = LIBRARY_SUPPLIED
        .iter()
        .find(|(_, flag)| arguments.iter().any(|argument| argument == flag))
    {
        return Err(supplied(member));
    }
    let out = text(&asked, "out")
        .ok_or_else(|| refuse("the request needs out: the folder the raise works in"))?;
    std::fs::create_dir_all(out)
        .map_err(|why| toolkit::Refusal::io("cannot create", Path::new(out), &why))?;
    arguments.extend(library_arguments(backend, tool, Path::new(out))?);
    arguments.extend(["--out".to_string(), out.to_string()]);
    let raised = read_request(&arguments)
        .and_then(|request| run(&request))
        .map_err(failed)?;
    Ok(answer(&raised.documents))
}

#[cfg(test)]
mod tests {
    //! The refusals that need no compiler.
    use super::*;
    use crate::testing::TestHost;

    /// Oracle: the test backend states no host compiler, so the refusal comes before the request is read.
    #[test]
    fn a_library_that_states_no_host_compiler_refuses_by_name() {
        let why = raise(&TestHost, "not even JSON").unwrap_err();
        assert!(why.message.contains("states no host C++ compiler"), "{why}");
    }
}
