//! The cuda AERIE as a loadable object: exports the library's entry table as the one symbol, `aerie_v1`.
//! The symbol lives here, in a crate nothing links, so that the rlib other crates link beside it never defines it.
#![warn(missing_docs)]
use aerie_lowering::door::AerieV1;

/// The build script's reader of the door's source list; here only so that its tests run with the crate's.
#[cfg(test)]
#[path = "../object_list.rs"]
mod object_list;

#[no_mangle]
/// The one symbol of the library: the entry table.
pub extern "C" fn aerie_v1() -> *const AerieV1 {
    aerie_cuda_lib::table()
}
