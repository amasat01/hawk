//! Kernels as the front end asks the lowering for them (`tests/data/typed_calls.jsonl`), lowered by the compiled libraries as the
//! door does: the nodes of the call's dump loaded into a fresh context, the request's facts answered by the target's library for a
//! machine of the test's own, and the lowering run on both.
use aerie_lowering::lower::request::{KernelAnswer, KernelRequest};
use aerie_lowering::Backend;
use aether_writers::contract::types::Target;
use aether_writers::contract::{Contract, Json};
use raptor_ir::door::{rx_ctx_free, rx_ctx_new, RX_OK};
use raptor_ir::dump::rx_load;
use std::path::Path;

/// The device compiler identity the device facts are asked with.
const DEVICE_COMPILER: &str =
    "/usr/local/cuda/bin/nvcc || Cuda compilation tools, release 12.6, V12.6.77 || 0";
/// The host compiler identity the host facts are asked with.
const HOST_COMPILER: &str = "/usr/bin/c++ || Apple clang version 21.0.0 || 0";

/// One line of the fixture: a kernel's typed request and the text of the nodes it names.
pub struct Call {
    /// The name of the line, which says the kernel and the target it is lowered for.
    pub name: String,
    /// The request as the front end states it, without a machine.
    request: Json,
    /// The dump text of the nodes the request's sinks name.
    dump: String,
}

/// Every line of the fixture, in file order.
pub fn calls() -> Vec<Call> {
    let text = std::fs::read_to_string(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/typed_calls.jsonl"
    ))
    .expect("the fixture");
    let part = |line: &Json, key: &str| line.get(key).expect("a member of the line").clone();
    text.lines()
        .map(|line| {
            let line = Contract::parse(line).expect("a line of JSON").0;
            Call {
                name: part(&line, "name").str().expect("a name").into(),
                request: part(&line, "request"),
                dump: part(&line, "dump").str().expect("a dump").into(),
            }
        })
        .collect()
}

/// The documents of `cards` that the library of `target` has, which is all it takes: a library refuses another's by name.
fn own_cards(target: Target, cards: &[(String, String)]) -> Vec<(String, String)> {
    let names = match target {
        Target::Host => aerie_cpu_lib::Cpu.card_names(),
        Target::Device => aerie_cuda_lib::Cuda.card_names(),
    };
    let own = |(name, _): &&(String, String)| names.contains(&name.as_str());
    cards.iter().filter(own).cloned().collect()
}

/// The facts the library of `target` answers for the test's machine with the data documents `cards` stated over its own.
fn facts_of(target: Target, cards: &[(String, String)]) -> String {
    let (name, compiler, mut stated) = match target {
        Target::Host => (
            "host",
            HOST_COMPILER,
            vec![("headers".to_string(), Json::Str("roots".into()))],
        ),
        Target::Device => ("cuda", DEVICE_COMPILER, vec![]),
    };
    if !cards.is_empty() {
        let docs = cards
            .iter()
            .map(|(name, text)| (name.clone(), Json::Str(text.clone())))
            .collect();
        stated.push(("cards".to_string(), Json::Obj(docs)));
    }
    aerie_replay::answer_named(
        &aerie_replay::merged_facts(),
        name,
        compiler,
        &aerie_cpu_lib::host_state::probe(),
        &Json::Obj(stated).to_text(),
    )
    .unwrap_or_else(|why| panic!("{name} facts: {why:?}"))
}

/// The answer of the library of the call's target to the call, with the data documents `cards` stated in the request (none: the
/// shipped ones). `exports_block` asks for the self-check block in the unit texts, as a text compiled alone does.
///
/// # Panics
/// Panics with the library's refusal when it refuses the call.
pub fn lowered(call: &Call, cards: &[(String, String)], exports_block: bool) -> KernelAnswer {
    let Json::Obj(mut members) = call.request.clone() else {
        panic!("{}: the request is an object", call.name);
    };
    let word = call.request.get("targets").map(|t| t.arr()[0].str());
    let target = match word.flatten() {
        Some("Host") => Target::Host,
        Some("Device") => Target::Device,
        other => panic!("{}: the request asks for {other:?}", call.name),
    };
    let cards = own_cards(target, cards);
    // the facts member is what the door derives from the machine the front end states; here the library answers for the test's
    members.push((
        "facts".into(),
        Json::Obj(vec![(
            format!("{target:?}"),
            Json::Str(facts_of(target, &cards)),
        )]),
    ));
    let mut request =
        KernelRequest::from_json(&Json::Obj(members).to_text()).expect("the request reads");
    // the door takes the image format of a device build from the machine the front end states
    request.image_format = (target == Target::Device).then(|| "Cubin".to_string());
    request.cards = cards;
    request.exports_block = exports_block;
    let ctx = rx_ctx_new();
    // SAFETY: `ctx` is the live context just made; the dump and the handle buffer outlive the calls.
    let loaded = unsafe {
        assert_eq!(raptor_wings::declare::rw_declare_kinds(ctx), RX_OK);
        let (mut handles, mut n) = (vec![0u32; 4096], 0usize);
        rx_load(
            ctx,
            call.dump.as_ptr().cast(),
            call.dump.len(),
            handles.as_mut_ptr(),
            handles.len(),
            &mut n,
        )
    };
    assert_eq!(loaded, RX_OK, "{}: the dump loads", call.name);
    let facts = Path::new(aerie_replay::facts_of(target));
    let text = request.to_json();
    let done = match target {
        Target::Host => aerie_lowering::lower::lower(&aerie_cpu_lib::Cpu, ctx, &text, facts),
        Target::Device => aerie_lowering::lower::lower(&aerie_cuda_lib::Cuda, ctx, &text, facts),
    };
    // SAFETY: `ctx` is not used again.
    unsafe { rx_ctx_free(ctx) };
    done.unwrap_or_else(|why| panic!("{}: {}", call.name, why.reason))
}
