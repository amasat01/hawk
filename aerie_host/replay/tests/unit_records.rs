//! The records and texts of the units the lowering writes for kernels as the front end asks for them (`tests/data/typed_calls.jsonl`):
//! the stages of a split kernel, the block sums of a key, the units of an automatic dispatch group, the events of a stop rule, the
//! entry names of a device unit and the matrix product of a dense contraction. The reference of each test is the property its name
//! states, worked out from the kernel's own definition in `regen_typed_calls.py`.
mod typed;
use aerie_lowering::lower::request::KernelAnswer;
use aerie_lowering::lower::unit_meta::{
    DerivedRole, Dispatch, DispatchStrategy, LinkForm, SlotRole, UnitMeta, WireDtype,
};
use aether_writers::contract::types::Target;

/// The answer of the library for the line `name` of the fixture.
fn answer(name: &str) -> KernelAnswer {
    let call = typed::calls()
        .into_iter()
        .find(|call| call.name == name)
        .unwrap_or_else(|| panic!("{name} is not a line of the fixture"));
    typed::lowered(&call, &[], true)
}

/// The unit of `answer` named `name`.
fn unit<'a>(answer: &'a KernelAnswer, name: &str) -> &'a UnitMeta {
    let found = answer.units.iter().find(|u| u.meta.name == name);
    &found
        .unwrap_or_else(|| panic!("no unit {name} in {:?}", names(answer)))
        .meta
}

/// The names of the units of `answer`, in order.
fn names(answer: &KernelAnswer) -> Vec<&str> {
    answer.units.iter().map(|u| u.meta.name.as_str()).collect()
}

/// The positions of the sample-count slots of a unit, with their types.
fn sample_counts(meta: &UnitMeta) -> Vec<(usize, WireDtype)> {
    let slots = meta.body.slots.iter().enumerate();
    let counts = slots.filter(|(_, slot)| slot.role == SlotRole::Nsamples);
    counts.map(|(at, slot)| (at, slot.dtype)).collect()
}

/// The compensation planes the cells of a unit name, one list per cell that has any.
fn compensations(meta: &UnitMeta) -> Vec<Vec<usize>> {
    meta.body
        .cells
        .iter()
        .filter_map(|cell| cell.comp_slots.clone())
        .collect()
}

/// The only dispatch record of a unit.
fn dispatch(meta: &UnitMeta) -> &Dispatch {
    assert_eq!(meta.body.dispatches.len(), 1, "{}", meta.name);
    &meta.body.dispatches[0]
}

/// A unit by name with the compensation planes its cells name and the positions of its sample-count slots.
type StageRow<'a> = (&'a str, &'a [Vec<usize>], &'a [usize]);

/// A line of the fixture with the rows of its units.
type Kernel<'a> = (&'a str, &'a [StageRow<'a>]);

#[test]
fn a_stage_names_the_planes_that_compensate_its_sum_cells_and_the_sample_count_is_unsigned_32_bit()
{
    // each row is a kernel, and for each of its stages the compensation planes its sum cells name and the sample-count slots it
    // has: a stage compensates each sum of its rows with the plane next to it, and the count slot is one the runtime fills
    let rows: [Kernel; 3] = [
        (
            "scaled_sum_host",
            &[
                ("scaled_sum_source", &[], &[]),
                ("scaled_sum", &[vec![1]], &[]),
            ],
        ),
        (
            "standard_host",
            &[
                ("standard_source", &[], &[6]),
                ("standard", &[vec![1]], &[3]),
                ("standard_2", &[vec![1]], &[4]),
                ("standard_3", &[vec![2]], &[]),
            ],
        ),
        (
            "centred_host",
            &[
                ("centred_source", &[], &[2]),
                ("centred", &[vec![1, 3, 5]], &[7]),
            ],
        ),
    ];
    for (line, units) in rows {
        let lowered = answer(line);
        for (name, planes, counts) in units {
            let meta = unit(&lowered, name);
            assert_eq!(compensations(meta), *planes, "{line}: {name}");
            let found = sample_counts(meta);
            assert!(
                found.iter().all(|(_, dtype)| *dtype == WireDtype::Uint32),
                "{line}: {name}: {found:?}"
            );
            let at: Vec<usize> = found.iter().map(|(at, _)| *at).collect();
            assert_eq!(at, *counts, "{line}: {name}");
        }
    }
}

#[test]
fn a_block_sum_sink_states_its_payload_as_its_keyed_record_and_a_sorted_scatter_has_none() {
    // the payload of a block sum is the shape of the value summed over the rows of a key: a vector of 8 and a matrix of 8 by 8
    for (line, payload) in [("grad_host", vec![8]), ("gram_host", vec![8, 8])] {
        let lowered = answer(line);
        let found: Vec<&Vec<i64>> = lowered
            .units
            .iter()
            .flat_map(|u| u.meta.body.keyed.iter().map(|keyed| &keyed.payload))
            .collect();
        assert_eq!(found, [&payload], "{line}");
    }
    // a scatter over a sorted index sums a scalar per segment: no keyed record and a sink of no payload
    let lowered = answer("by_segment_host");
    let meta = unit(&lowered, "by_segment");
    assert!(meta.body.keyed.is_empty());
    let sink = meta.body.slots.iter().find(|s| s.name == "acc").unwrap();
    assert!(sink.shape.is_empty());
}

#[test]
fn the_classify_unit_of_a_static_segmented_group_holds_the_record_of_its_own() {
    let lowered = answer("mix_auto_set_host");
    let class = dispatch(unit(&lowered, "mix_auto__cls"));
    // the classify unit writes the class plane and lists no branch, no sweep and no classify unit of its own
    assert_eq!(class.strategy, DispatchStrategy::Segmented);
    assert!(class.class_slot.is_some_and(|slot| slot < 1_000));
    assert_eq!(class.k, 3);
    assert_eq!(
        (class.mix_slot, class.stale_slot, class.offsets_slot),
        (None, None, None)
    );
    assert!(class.classify.is_none() && class.branches.is_empty() && class.sweep.is_none());
    // the branch units list the classify unit and write no class plane: the group is static
    for branch in ["mix_auto__k0", "mix_auto__k1", "mix_auto__k2"] {
        let record = dispatch(unit(&lowered, branch));
        assert_eq!(record.strategy, DispatchStrategy::Segmented, "{branch}");
        assert_eq!(record.k, 3, "{branch}");
        assert_eq!(record.classify.as_ref().unwrap().name, "mix_auto__cls");
        assert_eq!((record.class_slot, record.stale_slot), (None, None));
        assert!(record.sweep.is_none(), "{branch}");
    }
}

#[test]
fn each_branch_unit_of_a_segmented_kernel_lists_itself_alone_as_its_stage_with_scratch_of_its_own()
{
    // the branches are alternatives over runs of samples, never stages launched one after the other: a branch whose wide value is
    // placed in scratch records one stage (itself) and a scratch plane, as a kernel that is not segmented does
    let lowered = answer("fill_mask_seg_device");
    for name in [
        "fill_mask_seg__k0",
        "fill_mask_seg__k1",
        "fill_mask_seg__k2",
    ] {
        let meta = unit(&lowered, name);
        let stages: Vec<&str> = meta.stages.iter().map(|s| s.unit.name.as_str()).collect();
        assert_eq!(stages, [name]);
        assert_eq!(meta.body.team_planes.len(), 1, "{name}");
    }
}

#[test]
fn a_device_unit_states_the_two_entry_names_its_text_holds_and_a_host_unit_states_none() {
    // the reference is the unit's own text: the symbols of its persistent and range entries
    let device = answer("walker_device");
    let finish = unit(&device, "walker").finish.as_ref().unwrap();
    assert_eq!(
        finish.device_persist_function.as_deref(),
        Some("walker_persist")
    );
    assert_eq!(
        finish.device_range_function.as_deref(),
        Some("walker_range")
    );
    let text = &device.units[0]
        .texts
        .iter()
        .find(|t| t.target == Target::Device)
        .expect("a device text")
        .text;
    assert!(text.contains("void walker_persist(") && text.contains("void walker_range("));
    let host = answer("walker_host");
    let finish = unit(&host, "walker").finish.as_ref().unwrap();
    assert_eq!(finish.device_persist_function, None);
    assert_eq!(finish.device_range_function, None);
}

#[test]
fn an_asked_set_adds_its_units_and_the_references_to_them_and_changes_nothing_else() {
    let (plain, asked) = (answer("mix_auto_host"), answer("mix_auto_set_host"));
    assert_eq!(names(&plain), ["mix_auto"]);
    assert_eq!(
        names(&asked),
        [
            "mix_auto",
            "mix_auto__k0",
            "mix_auto__k1",
            "mix_auto__k2",
            "mix_auto__cls"
        ]
    );
    // the fused unit's text is the same
    let texts = |a: &KernelAnswer| -> Vec<String> {
        a.units[0].texts.iter().map(|t| t.text.clone()).collect()
    };
    assert_eq!(texts(&plain), texts(&asked));
    // its record differs by the references to the set's units and nothing else
    let (before, after) = (unit(&plain, "mix_auto"), unit(&asked, "mix_auto"));
    let record = dispatch(after);
    assert_eq!(record.strategy, DispatchStrategy::Auto);
    assert_eq!(record.classify.as_ref().unwrap().name, "mix_auto__cls");
    let listed: Vec<&str> = record.branches.iter().map(|b| b.name.as_str()).collect();
    assert_eq!(listed, ["mix_auto__k0", "mix_auto__k1", "mix_auto__k2"]);
    assert!(record.sweep.is_none());
    let mut stripped = after.clone();
    stripped.body.dispatches[0].classify = None;
    stripped.body.dispatches[0].branches.clear();
    assert_eq!(&stripped, before);
}

#[test]
fn the_units_of_an_asked_set_are_those_of_the_segmented_form_of_the_same_kernel() {
    let (asked, twin) = (answer("mix_auto_set_host"), answer("mix_segmented_host"));
    for name in [
        "mix_auto__k0",
        "mix_auto__k1",
        "mix_auto__k2",
        "mix_auto__cls",
    ] {
        let (ours, theirs) = (unit(&asked, name), unit(&twin, name));
        assert_eq!(ours, theirs, "{name}: the record");
        let text = |a: &KernelAnswer| {
            let found = a.units.iter().find(|u| u.meta.name == name).unwrap();
            found
                .texts
                .iter()
                .map(|t| t.text.clone())
                .collect::<Vec<_>>()
        };
        assert_eq!(text(&asked), text(&twin), "{name}: the text");
    }
}

#[test]
fn every_group_states_its_branch_count_and_every_sweep_is_the_switch_form() {
    // `mix_auto` has three branches: every record of its group says so, and the units of the set list three
    let lowered = answer("mix_auto_set_host");
    for unit in &lowered.units {
        let record = dispatch(&unit.meta);
        assert_eq!(record.k, 3, "{}", unit.meta.name);
        assert!(record.branches.is_empty() || record.branches.len() == 3);
    }
    // a segmented group whose selector the step writes answers with a sweep unit, which is the switch form over the active set
    let lowered = answer("mix_state_host");
    let sweep = dispatch(unit(&lowered, "mix_state__sweep"));
    assert_eq!((sweep.strategy, sweep.k), (DispatchStrategy::Switch, 3));
    for branch in ["mix_state__k0", "mix_state__k1", "mix_state__k2"] {
        let record = dispatch(unit(&lowered, branch));
        assert_eq!(record.sweep.as_ref().unwrap().name, "mix_state__sweep");
        assert_eq!(record.branches.len(), 3, "{branch}");
    }
}

#[test]
fn a_kernel_with_a_finish_states_as_many_events_as_its_stop_rule_has_comparisons() {
    // each stop rule of these kernels is one comparison (`below < 0`, `x > 1e9`, `cn >= steps`)
    for (line, name) in [
        ("event_untimed_host", "event_untimed"),
        ("walker_host", "walker"),
        ("walker_device", "walker"),
        ("fill_mask_seg_device", "fill_mask_seg__k0"),
    ] {
        let lowered = answer(line);
        let finish = unit(&lowered, name).finish.as_ref().unwrap();
        assert_eq!(finish.n_events, 1, "{line}");
    }
}

#[test]
fn a_dense_contraction_is_written_with_its_kernel_and_states_one_matrix_product() {
    // `spline_contract` sums 4 rows of a table of 4 by 3 against 5 staged samples: one product of the samples (4 by 5, stored the
    // other way round) with the table (4 by 3) into a result of 5 samples by 3 outputs
    let lowered = answer("spline_contract_host");
    let contraction = lowered.units[0]
        .contraction
        .as_ref()
        .expect("a contraction");
    assert_eq!(contraction.route, "gemm");
    let calls = &contraction.products.calls;
    assert_eq!(calls.len(), 1);
    let product = &calls[0];
    assert_eq!((product.a_rows, product.a_cols), (4, 5));
    assert_eq!((product.b_rows, product.b_cols), (4, 3));
    assert_eq!((product.c_rows, product.c_cols), (5, 3));
    let slot_name = |at: usize| lowered.units[0].meta.body.slots[at].name.as_str();
    assert_eq!(
        (
            slot_name(product.a_slot),
            slot_name(product.b_slot),
            slot_name(product.c_slot)
        ),
        ("feat", "w_fold", "y")
    );
    assert_eq!(
        lowered.units[0].meta.gemm.as_ref(),
        Some(&contraction.products)
    );
}

#[test]
fn the_reverse_a_recorded_graph_takes_of_a_keyed_store_is_a_cut_unit_that_links_the_plane_the_launch_finished(
) {
    let answer = answer("keyed_store_reversed_host");
    let lister = answer
        .units
        .iter()
        .find(|u| {
            u.meta
                .derived
                .as_ref()
                .is_some_and(|d| d.role == DerivedRole::StepVjp)
        })
        .unwrap_or_else(|| panic!("no step reverse in {:?}", names(&answer)))
        .meta
        .clone();
    // the reverse's own winners: one stage claims the lanes, one gives the cotangents, and the unit that lists them has no entry
    assert!(lister.stages.len() >= 2, "{:?}", names(&answer));
    let slot = |name: &str| lister.body.slots.iter().position(|s| s.name == name);
    let finished = lister
        .derived
        .as_ref()
        .unwrap()
        .links
        .iter()
        .filter(|l| l.form == LinkForm::Finished)
        .map(|l| l.slot)
        .collect::<Vec<_>>();
    assert_eq!(
        finished,
        vec![slot("y").expect("the finished plane is a slot")]
    );
    // the plane the run makes for its winners is no slot of the unit the caller binds
    assert!(slot("bar_y_winner").is_none());
}
