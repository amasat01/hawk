#!/bin/sh
# The raise checked through the front end: the kernels aether's tests/raise/run.sh raised are made into hawk kernels,
# compared by digest with their hawk-authored twins, built and run by a backend, and held to their references.
#
# needs   PYTHON      an interpreter that imports hawk with a cpu backend
#         AETHER_SRC  an aether checkout on which tests/raise/run.sh has run: its out/ holds the raised documents and
#                     the native runs these legs read; its expected/digests.txt is the digest reference; its project/
#                     and its headers build the driver's normal arm
#         CXX         a C++20 compiler
#         RAPTOR_IR   the raptor checkout run.sh was given (its integer header)
# Every leg prints one line that starts with LEG; the last line is ALL OK or the count of red legs.
cd "$(dirname "$0")" || exit 2
: "${PYTHON:?set PYTHON to an interpreter that imports hawk with a cpu backend}" "${CXX:?set CXX to a C++20 compiler}"
: "${AETHER_SRC:?set AETHER_SRC to an aether checkout on which tests/raise/run.sh has run}" "${RAPTOR_IR:?set RAPTOR_IR to the raptor checkout run.sh was given}"
AETHER_RAISE_TESTS=$AETHER_SRC/tests/raise
export AETHER_RAISE_TESTS
raised=$AETHER_RAISE_TESTS/out
[ -d "$raised" ] || { echo "no $raised: run aether's tests/raise/run.sh first"; exit 2; }
aether=$AETHER_SRC
example=$AETHER_RAISE_TESTS/project
flags="-std=c++20 -O1 -Wall -Wextra -I$RAPTOR_IR/rs/core/include"
red=0
leg() { if [ "$2" = 0 ]; then echo "LEG $1: PASS"; else echo "LEG $1: RED"; red=$((red + 1)); fi; }
rm -rf out && mkdir -p out

# The value legs compare a unit the backend builds with the normal arm built above. The two need
# not agree to the last bit (fused multiply-add, two math libraries): each leg pins the ulp bound
# that ulp.py derives from the kernel's IR.
"$PYTHON" raised_kernels.py > out/raised_kernels.log 2>&1 && [ "$(grep -c 'within the bound$' out/raised_kernels.log)" = 9 ]
leg "eight raised kernels build and run through hawk, within their ulp bound of the normal arm" $?
grep "^digest " out/raised_kernels.log > out/digests.txt; cmp -s "$AETHER_RAISE_TESTS/expected/digests.txt" out/digests.txt
leg "canonical digests of the eleven raised kernels equal the reference" $?
"$PYTHON" digest_twins.py > out/digest_twins.log 2>&1 && [ "$(grep -c ' equal True$' out/digest_twins.log)" = 8 ]
leg "eight of the raised kernels have the digest of their hawk-authored twin" $?
"$PYTHON" check_bucket.py > out/bucket_values.log 2>&1 && grep -q "mismatches against the normal C++ arm: 0 of" out/bucket_values.log
leg "the raised integer kernel builds and runs through hawk, equal to the normal arm" $?
$CXX $flags -I$example/physics/include -I$example/numerics/include "-I$aether" driver_values.cpp -o out/driver_values \
    && ./out/driver_values > out/driver_values.txt && "$PYTHON" driver_check.py > out/driver_values.log 2>&1 \
    && [ "$(grep -c 'within the bound$' out/driver_values.log)" = 4 ]
leg "the four kernels the driver raised run through hawk, within their ulp bound of the normal arm" $?
"$PYTHON" views_check.py > out/views_values.log 2>&1 && [ "$(grep -c '^digest .* equal True$' out/views_values.log)" = 6 ] \
    && [ "$(grep -c 'within the bound$' out/views_values.log)" = 6 ]
leg "the six view kernels: digests equal their hawk twins, built units within their ulp bound of the normal arm" $?
"$PYTHON" group_check.py > out/group_values.log 2>&1 && [ "$(grep -c '^digest .* equal True$' out/group_values.log)" = 7 ] \
    && [ "$(grep -c 'within the bound$' out/group_values.log)" = 6 ] && grep -q "^groupKeyed: rank and size equal the reference$" out/group_values.log
leg "the seven group kernels: digests equal their hawk twins, built units equal their NumPy references" $?
"$PYTHON" wave_unit.py > out/wave_values.log 2>&1 && grep -q "within the bound$" out/wave_values.log
leg "the math kernel as a built unit is within its ulp bound of the normal arm" $?

"$PYTHON" small_check.py > out/small_values.log 2>&1 && [ "$(grep -c '^digest .* equal True$' out/small_values.log)" = 6 ] \
    && grep -q "^samplePlace: index, position and count equal the reference$" out/small_values.log \
    && grep -q "^finishAbove: result and mask equal the reference$" out/small_values.log \
    && grep -q "^sampleSums ordered sum: refused by name$" out/small_values.log \
    && [ "$(grep -c '^sampleSums .*within the bound$' out/small_values.log)" = 3 ] \
    && [ "$(grep -c '^sampleSums .*: equal the reference$' out/small_values.log)" = 2 ] \
    && grep -q "^sampleTotals ordered sum: refused by name$" out/small_values.log \
    && [ "$(grep -c '^sampleTotals .*within the bound$' out/small_values.log)" = 2 ] \
    && [ "$(grep -c '^sampleTotals .*: equal the reference$' out/small_values.log)" = 2 ] \
    && [ "$(grep -c '^sampleWinners .*: equal the reference$' out/small_values.log)" = 2 ] \
    && [ "$(grep -c '^scatterTotals .*within the bound$' out/small_values.log)" = 2 ]
leg "the small-value kernels: digests equal their hawk twins, built units equal their NumPy references (the winners with a tie and a NaN sample)" $?

"$PYTHON" scalar_check.py > out/scalar_values.log 2>&1 && [ "$(grep -c '^digest .* equal True$' out/scalar_values.log)" = 5 ] \
    && [ "$(grep -c 'within the bound$' out/scalar_values.log)" = 3 ] && grep -q "^mathFlags: equal to the reference$" out/scalar_values.log \
    && grep -q "^integerHelpers: equal to the reference$" out/scalar_values.log
leg "the five scalar-call kernels: digests equal their hawk twins (integers: nodes built directly), built units equal their NumPy references" $?

"$PYTHON" atomic_check.py > out/atomic_values.log 2>&1 && [ "$(grep -c '^digest .* equal True$' out/atomic_values.log)" = 3 ] \
    && [ "$(grep -c ': equal to the reference$' out/atomic_values.log)" = 3 ]
leg "the three atomic-update kernels: digests equal their hawk twins, built units equal their NumPy references" $?

"$PYTHON" atomic_or_check.py > out/atomic_or_values.log 2>&1 && grep -q "^digest atomicOr equal True$" out/atomic_or_values.log \
    && grep -q "^atomicOr: equal to the reference$" out/atomic_or_values.log
leg "the atomic-or kernel: digest equals its hawk twin, built unit equals its NumPy reference" $?

"$PYTHON" edge_check.py > out/edge_values.log 2>&1 && grep -q "^digest tableEdges equal True$" out/edge_values.log \
    && grep -q "^tableEdges: equal to the reference$" out/edge_values.log
leg "the edge-rule kernel: digest equals its hawk twin, built unit equals its NumPy reference" $?

"$PYTHON" edge_native_check.py "$raised/edges_native_values.txt" > out/edges_native_check.log 2>&1 \
    && grep -q "^tableEdges native: equal to the reference$" out/edges_native_check.log
leg "the edge-rule kernel run natively equals the NumPy reference of the raised unit" $?

"$PYTHON" edge_zero_check.py > out/edge_zero_values.log 2>&1 && [ "$(grep -c '^digest .* equal True$' out/edge_zero_values.log)" = 2 ] \
    && [ "$(grep -c ': equal to the reference$' out/edge_zero_values.log)" = 2 ]
leg "the zero-edge kernels: digests equal their hawk twins, built units equal their NumPy references" $?

"$PYTHON" scatter_edge_check.py > out/scatter_edge_values.log 2>&1 && [ "$(grep -c '^digest .* equal True$' out/scatter_edge_values.log)" = 7 ] \
    && [ "$(grep -c 'within the bound$' out/scatter_edge_values.log)" = 5 ] \
    && [ "$(grep -c ': equal to the reference$' out/scatter_edge_values.log)" = 2 ]
leg "the scatter kernels: digests equal their hawk twins, the edge kernels equal np.add.at on the mapped key, the ordered folds equal np.minimum.at and np.maximum.at" $?

"$PYTHON" loop_stores_check.py > out/loop_stores_values.log 2>&1 && grep -q "^digest loopStores equal True$" out/loop_stores_values.log \
    && grep -q "^loopStores: equal to the reference$" out/loop_stores_values.log
leg "the loop-store kernel: digest equals its hawk twin, built unit equals its NumPy reference" $?

"$PYTHON" coupled_check.py > out/coupled_values.log 2>&1 && grep -q "^digest coupledPair equal True$" out/coupled_values.log \
    && grep -q "^coupledPair: .*within the bound$" out/coupled_values.log
leg "the coupled-carry kernel: digest equals its hawk twin, built unit within its ulp bound of NumPy" $?

"$PYTHON" vector_check.py > out/vector_values.log 2>&1 && [ "$(grep -c '^digest .* equal True$' out/vector_values.log)" = 5 ] \
    && [ "$(grep -c 'within the bound$' out/vector_values.log)" = 11 ]
leg "the five vector kernels: digests equal their hawk twins, built units within their ulp bound of NumPy" $?

"$PYTHON" tensor_compare_check.py > out/tensor_compare.log 2>&1 && [ "$(grep -c 'spelled True, digest equal True, values within the bound of NumPy True$' out/tensor_compare.log)" = 2 ]
leg "a component-wise comparison and select on tensors: written, raised to the same digest, values within the bound of NumPy" $?

"$PYTHON" scratch_loops_check.py > out/scratch_loops_values.log 2>&1 && [ "$(grep -c 'within the bound$' out/scratch_loops_values.log)" = 6 ]
leg "the six recurrence kernels: built units within their ulp bound of NumPy" $?

"$PYTHON" loop_bounds_check.py > out/loop_bounds_values.log 2>&1 && [ "$(grep -c '^digest .* equal True$' out/loop_bounds_values.log)" = 4 ] \
    && [ "$(grep -c 'within the bound$' out/loop_bounds_values.log)" = 4 ]
leg "the four loop-bound kernels: digests equal the < spelling or a hawk loop counting down, built units within their ulp bound of NumPy" $?

"$PYTHON" early_break_check.py > out/early_break_values.log 2>&1 && [ "$(grep -c '^digest .* equal True$' out/early_break_values.log)" = 3 ] \
    && [ "$(grep -c 'within the bound$' out/early_break_values.log)" = 3 ]
leg "the three loops that end early: digests equal their hawk twins, built units within their ulp bound of NumPy" $?

"$PYTHON" compensated_check.py > out/compensated_values.log 2>&1 && [ "$(grep -c 'within the bound$' out/compensated_values.log)" = 4 ] \
    && [ "$(grep -c 'worse than the bound$' out/compensated_values.log)" = 2 ]
leg "the compensated sums are within their bound of math.fsum, and the plain sum is worse than it" $?

"$PYTHON" traced_values_check.py > out/traced_values_values.log 2>&1 && [ "$(grep -c ': equal to NumPy$' out/traced_values_values.log)" = 2 ]
leg "the integer-combination and literal-choice kernels: built units equal their NumPy references" $?

"$PYTHON" accumulate_check.py > out/accumulate_values.log 2>&1 && [ "$(grep -c '^digest .* equal True$' out/accumulate_values.log)" = 3 ] \
    && [ "$(grep -c 'within the bound$' out/accumulate_values.log)" = 3 ]
leg "the three accumulating kernels: digests equal their hawk twins, built units on a non-zero plane within their ulp bound of NumPy" $?

"$PYTHON" lane_sum_check.py > out/lane_sum_values.log 2>&1 && [ "$(grep -c '^digest .* equal True$' out/lane_sum_values.log)" = 5 ] \
    && [ "$(grep -c '^grid .* equal True$' out/lane_sum_values.log)" = 5 ] \
    && [ "$(grep -c 'within the bound$' out/lane_sum_values.log)" = 5 ]
leg "the five kernels over some axes: digests and launch grids equal their hawk twins, built units within their bound of NumPy" $?

"$PYTHON" matrix_check.py > out/matrix_values.log 2>&1 && [ "$(grep -c '^digest .* equal True$' out/matrix_values.log)" = 4 ] \
    && [ "$(grep -c 'within the bound$' out/matrix_values.log)" = 10 ]
leg "the four matrix kernels: digests equal their hawk twins, built units within their ulp bound of NumPy" $?

"$PYTHON" factor_check.py > out/factor_values.log 2>&1 && [ "$(grep -c '^digest .* equal True$' out/factor_values.log)" = 9 ] \
    && [ "$(grep -c 'within the bound$' out/factor_values.log)" = 22 ] \
    && [ "$(grep -c ' equal to NumPy' out/factor_values.log)" = 6 ]
leg "the factorisation kernels: nine digests equal their hawk twins (hawk spells no transposed or triangular solve), built units within their bound of NumPy and every status equal to NumPy's" $?

"$PYTHON" sample_check.py > out/sample_values.log 2>&1 && grep -q "^digest tableSample equal True$" out/sample_values.log \
    && grep -q "^digest tableRise equal True$" out/sample_values.log \
    && [ "$(grep -c 'within the bound$' out/sample_values.log)" = 3 ] && grep -q "^tableSample nearest: equal to the reference$" out/sample_values.log \
    && grep -q "^tableRise rise: equal to the reference$" out/sample_values.log
leg "the sampled-read kernels: digests equal their hawk twins, built units within their ulp bound of np.interp, equal to the nearest element and to the NumPy rise" $?

"$PYTHON" sample_check.py "$raised/sample_native_values.txt" > out/sample_native_check.log 2>&1 \
    && [ "$(grep -c 'within the bound$' out/sample_native_check.log)" = 3 ] \
    && grep -q "^tableSample native nearest: equal to the reference$" out/sample_native_check.log \
    && grep -q "^tableRise native rise: equal to the reference$" out/sample_native_check.log
leg "the sampled-read kernels run natively are within their ulp bound of np.interp, equal to the nearest element and to the NumPy rise" $?

"$PYTHON" index_check.py > out/index_values.log 2>&1 && grep -q "^digest indexBesideReal equal True$" out/index_values.log \
    && grep -q "^digest indexCompared equal True$" out/index_values.log \
    && grep -q "^indexBesideReal: within the bound of the reference$" out/index_values.log \
    && grep -q "^indexCompared: within the bound of the reference$" out/index_values.log
leg "the loop index beside a real and compared in an aether::Int: digests equal their hawk twins and the built units are within their bound of NumPy" $?

"$PYTHON" geometry_check.py > out/geometry_values.log 2>&1 && [ "$(grep -c '^digest .* equal True$' out/geometry_values.log)" = 2 ] \
    && [ "$(grep -c 'within the bound$' out/geometry_values.log)" = 9 ] \
    && [ "$(grep -c 'hit flags equal to NumPy' out/geometry_values.log)" = 3 ]
leg "the ray and quaternion kernels: digests equal their hawk twins, built units within their bound of NumPy" $?

if [ $red = 0 ]; then echo "ALL OK"; else echo "RED LEGS: $red"; exit 1; fi
