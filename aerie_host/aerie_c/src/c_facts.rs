//! The facts of the c target: the optimisation levels, the fusion row and the machine record, read from the library's own
//! `c_build.json`. A C unit is for no processor, so the record states no instruction set.
use crate::Stated;
use aerie_lowering::facts::{
    fusion_row, member, names_of, text_of, weights_json, weights_of, CardSet, Failed, FusionRow,
};
use aether_writers::contract::Json;

/// The document that states the check compile, the levels and the fusion row.
const FILE: &str = "c_build.json";

/// The optimisation level a check compile gets when none is asked.
///
/// # Errors
/// Refuses a document that does not state it.
pub fn default_opt_level(cards: &CardSet) -> Result<String, Failed> {
    Ok(text_of(&cards.json(FILE)?, FILE, "default_opt_level")?)
}

/// The optimisation levels the document lists.
///
/// # Errors
/// Refuses a document that does not list them.
pub fn opt_levels(cards: &CardSet) -> Result<Vec<String>, Failed> {
    Ok(names_of(&cards.json(FILE)?, FILE, "opt_levels")?)
}

/// The fusion row of the target: serial C launches nothing, so the document's row has no costs.
///
/// # Errors
/// Refuses a document whose row does not match the schema.
pub fn c_fusion(cards: &CardSet) -> Result<FusionRow, Failed> {
    let card = cards.json(FILE)?;
    fusion_row(member(&card, FILE, "fusion")?, FILE).map_err(|reason| cards.defect(FILE, reason))
}

/// The machine record of the target: exact libm, no routed powers, the select weights and the check compile's argv with the level
/// put in (`{compiler}`, `{header_dir}`, `{source}` and `{object}` are places the tool side fills).
///
/// # Errors
/// Refuses a level the document does not list and a document that does not match the schema.
pub fn c_machine(cards: &CardSet, stated: &Stated) -> Result<Json, Failed> {
    let card = cards.json(FILE)?;
    let level = match &stated.opt_level {
        Some(level) => level.clone(),
        None => default_opt_level(cards)?,
    };
    if !opt_levels(cards)?.contains(&level) {
        return Err(Failed::Bad(format!("unknown optimisation level {level}")));
    }
    let check = member(&card, FILE, "check").map_err(|reason| cards.defect(FILE, reason))?;
    let argv: Vec<Json> = check
        .arr()
        .iter()
        .map(|word| Json::Str(word.str().unwrap_or_default().replace("{level}", &level)))
        .collect();
    let weights = weights_of(&card, FILE, None).map_err(|reason| cards.defect(FILE, reason))?;
    Ok(Json::Obj(vec![
        ("exact_libm".into(), Json::Bool(true)),
        ("routed_pow".into(), Json::Bool(false)),
        ("select_weight".into(), weights_json(weights)),
        (
            "host_build".into(),
            Json::Obj(vec![("check".into(), Json::Arr(argv))]),
        ),
    ]))
}
