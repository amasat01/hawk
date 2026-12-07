//! The c AERIE: the library that lowers kernels to freestanding C99 for an embedded build. It serves the `c` target alone: a unit
//! is a source, a header and a report, checked with the machine's C compiler and never linked. The `door` package beside it exports
//! the entry table every AERIE hands out as the one symbol, `aerie_v1`.
#![warn(missing_docs)]
#![warn(clippy::missing_docs_in_private_items)]
use aerie_lowering::backend::{Backend, Renderer};
use aerie_lowering::door::{table as door_table, AerieV1};
use aerie_lowering::facts::{stated_closed, stated_text, CardSet, Failed};
use aerie_lowering::lower::card::TargetCards;
use aerie_lowering::lower::request::KernelRequest;
use aether_writers::contract::types::Target;
use aether_writers::contract::Json;
use aether_writers::refuse::Refusal;
use std::ffi::CStr;
use std::sync::OnceLock;
use toolkit::{Env, Toolkit};

/// The `hawk_version` member of a report: the library's own generator stamp.
pub(crate) const GENERATOR: &str = aether_writers::unit::c::GENERATOR;

mod audit;
mod c_facts;
mod card;
mod unit_build;

/// The table's abi number, read from include/aerie.h by the build script (the one source of it).
const ABI: u32 = include!(concat!(env!("OUT_DIR"), "/abi.rs"));
/// The library's identity: 64 hex digits, fixed at build time.
const IDENTITY: &str = include_str!(concat!(env!("OUT_DIR"), "/identity.txt"));
/// The data documents a caller may replace for one call.
const CARDS: [&str; 2] = ["build.json", "c_build.json"];
/// The library's own tool table: how its compiler is found, probed and limited.
const TOOL_TABLE: &str = include_str!("../facts/tools.json");

/// What the running machine reports to this backend's facts: nothing, a C unit is not for a processor.
pub struct Probe;

/// The machine a caller states: only the optimisation level of the check compile.
#[derive(Default)]
pub struct Stated {
    /// The optimisation level of the check compile (`O0` to `O3`), in place of the default.
    pub opt_level: Option<String>,
}

/// The backend of this library.
#[derive(Default)]
pub struct CBackend;

impl Backend for CBackend {
    type Probe = Probe;
    type Stated = Stated;
    fn name(&self) -> &'static CStr {
        c"c"
    }
    fn target_name(&self) -> &'static str {
        "c"
    }
    fn probe(&self) -> Probe {
        Probe
    }
    fn read_stated(&self, record: &Json) -> Result<Stated, Failed> {
        stated_closed(record, &["opt_level"])?;
        Ok(Stated {
            opt_level: stated_text(record, "opt_level")?,
        })
    }
    fn option_names(&self) -> &'static [&'static str] {
        &["profile"]
    }
    fn abi(&self) -> u32 {
        ABI
    }
    fn identity(&self) -> &'static str {
        IDENTITY
    }
    fn target(&self) -> Target {
        Target::Host
    }
    fn format(&self) -> &'static str {
        "c"
    }
    fn card_names(&self) -> &'static [&'static str] {
        &CARDS
    }
    fn machine(
        &self,
        cards: &CardSet,
        _compiler: &str,
        _probe: &Probe,
        stated: &Stated,
    ) -> Result<Json, Failed> {
        c_facts::c_machine(cards, stated)
    }
    fn cards(
        &self,
        docs: &CardSet,
        _request: &KernelRequest,
    ) -> Result<Box<dyn TargetCards>, Refusal> {
        card::HostCards::of_docs(docs).map(|cards| Box::new(cards) as Box<dyn TargetCards>)
    }
    fn opt_levels(&self, cards: &CardSet) -> Result<Vec<String>, Failed> {
        c_facts::opt_levels(cards)
    }
    fn default_opt_level(&self, cards: &CardSet) -> Result<String, Failed> {
        c_facts::default_opt_level(cards)
    }
    fn stated_machine(&self, _cards: &CardSet, machine: &Json) -> Result<(String, String), Failed> {
        unit_build::stated_machine(machine)
    }
    fn build_unit(
        &self,
        req: &Json,
        machine: &Json,
        root: &std::path::Path,
    ) -> Result<String, toolkit::Refusal> {
        unit_build::build_unit(req, machine, root)
    }
    fn link(
        &self,
        _parts: &str,
        _set_text: &str,
        _name: &str,
        _root: &std::path::Path,
    ) -> Result<String, toolkit::Refusal> {
        Err(aerie_lowering::tool::refuse(
            "the c library makes source, not a library: a set of C units is not linked; compile the files it wrote",
        ))
    }
    fn toolkit(&self) -> Result<&'static Toolkit, toolkit::Refusal> {
        /// The tool side, made on first use from the table and the process environment.
        static TOOLKIT: OnceLock<Result<Toolkit, toolkit::Refusal>> = OnceLock::new();
        TOOLKIT
            .get_or_init(|| Toolkit::new(TOOL_TABLE, &[], Env::process()))
            .as_ref()
            .map_err(Clone::clone)
    }
    fn state(&self, op: &str, root: &std::path::Path) -> Result<String, toolkit::Refusal> {
        unit_build::state(&CBackend.toolkit()?.state(op, root)?, op, root)
    }
    fn render(&self) -> Renderer {
        aether_writers::c_render
    }
}

/// The entry table of the library.
pub fn table() -> &'static AerieV1 {
    /// The table, made on first use.
    static TABLE: OnceLock<AerieV1> = OnceLock::new();
    TABLE.get_or_init(door_table::<CBackend>)
}

#[cfg(test)]
mod tests {
    //! The manifest row of the library names its object by the vocabulary of the entry kinds.
    use super::*;

    /// The manifest's format word and the library's are one word, the library's own.
    #[test]
    fn the_format_word_of_the_library_is_the_manifest_word() {
        assert_eq!(CBackend.format(), "c");
        assert!(include_str!("../aerie.json").contains("\"format\": \"c\""));
    }
}
