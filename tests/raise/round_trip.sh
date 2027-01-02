#!/bin/sh
# Round trip through the front end: the pairs of first and second IR that aether's tests/raise/round_trip.sh leaves
# (every kernel written back by the writers and raised again) must have one digest, and the value checks run on the
# second documents; hawk's derivatives of the factorisation kernels are written back and built natively.
#
# needs   PYTHON, CXX, RAPTOR_IR and AETHER_SRC as run.sh here; aether's tests/raise/run.sh and round_trip.sh have run on
#         AETHER_SRC (its writer example author_text is built there)
# output  one line per kernel (same or different), the VALUE rows, and ROUND TRIP OK when nothing is different
cd "$(dirname "$0")" || exit 2
: "${PYTHON:?set PYTHON to an interpreter that imports hawk with a cpu backend}" "${CXX:?set CXX to a C++20 compiler}"
: "${AETHER_SRC:?set AETHER_SRC to an aether checkout on which tests/raise/round_trip.sh has run}" "${RAPTOR_IR:?set RAPTOR_IR to the raptor checkout}"
AETHER_RAISE_TESTS=$AETHER_SRC/tests/raise
export AETHER_RAISE_TESTS
here=$(pwd)
written=$AETHER_RAISE_TESTS/out/round_trip
pairs=$written/pairs.txt
[ -f "$pairs" ] || { echo "no $pairs: run aether's tests/raise/round_trip.sh first"; exit 2; }
writer=$AETHER_SRC/rs/writers/target/release/examples/author_text
trips=out/round_trip
rm -rf "$trips" && mkdir -p "$trips"
covered=0

"$PYTHON" round_trip_digest.py "$pairs" > "$trips/digests.txt" 2> "$trips/digests.err" \
    || { echo "the digest judge failed: see $trips/digests.err"; exit 1; }
while read -r name verdict; do
    echo "$name: $verdict"
    if [ "$verdict" = different ]; then echo "$name digest" >> "$trips/different.txt"; else covered=$((covered + 1)); fi
done < "$trips/digests.txt"
# The value rows: the existing checks of a math kernel set and of the group kernels, run on the
# SECOND documents (copied under the names the checks read); each check compares the unit hawk
# builds from them with its NumPy reference and the digest with the hawk-authored twin.
value_row() {
    script=$1; kernel_names=$2; expect=$3; pattern=${4:-equal True$}
    folder=$trips/value_${script%.py}; mkdir -p "$folder"
    for kernel in $kernel_names; do
        for suffix in ir planes; do cp "$written/$kernel/again/roundtrip_$kernel.$suffix" "$folder/physics_$kernel.$suffix" || return 1; done
    done
    sed "s|^out = .*|out = pathlib.Path(\"$here/$folder\")|" "$script" > "$trips/$script"
    PYTHONPATH="$here:${PYTHONPATH:-}" "$PYTHON" "$trips/$script" > "$folder/values.log" 2>&1 || return 1
    [ "$(grep -c -E "$pattern" "$folder/values.log")" = "$expect" ]
}
value_red=0
if value_row scalar_check.py "mathUnary mathRounding mathBinary mathFlags integerHelpers" 5; then
    echo "VALUE math kernels on the second IR: equal to their references (scalar_check.py)"
else value_red=$((value_red + 1)); echo "VALUE math kernels on the second IR: RED (see $trips/value_scalar_check/values.log)"; fi
if value_row group_check.py "groupTotal groupRunning groupBefore groupRing groupVectorTotal groupRows groupKeyed" 7; then
    echo "VALUE group kernels on the second IR: equal to their references (group_check.py)"
else value_red=$((value_red + 1)); echo "VALUE group kernels on the second IR: RED (see $trips/value_group_check/values.log)"; fi
if value_row matrix_check.py "matrixProducts matrixTransposes matrixSquares vectorChoices" 4; then
    echo "VALUE matrix kernels on the second IR: equal to their references (matrix_check.py)"
else value_red=$((value_red + 1)); echo "VALUE matrix kernels on the second IR: RED (see $trips/value_matrix_check/values.log)"; fi
if value_row factor_check.py "luSolve2 luSolve3 luSolve4 choleskySolve2 choleskySolve3 choleskySolve4 choleskyFromSolve factorStatus3 eighParts transposedSolve3 triangularSolve3" 9; then
    echo "VALUE factorisation kernels on the second IR: equal to their references (factor_check.py)"
else value_red=$((value_red + 1)); echo "VALUE factorisation kernels on the second IR: RED (see $trips/value_factor_check/values.log)"; fi

if value_row compensated_check.py "plainSum libraryCompensated kahanSum neumaierSum" 6 'within the bound$|worse than the bound$'; then
    echo "VALUE table-sum kernels on the second IR: compensated within their bound, the plain sum worse (compensated_check.py)"
else value_red=$((value_red + 1)); echo "VALUE table-sum kernels on the second IR: RED (see $trips/value_compensated_check/values.log)"; fi

if value_row lane_sum_check.py "rowShares rowCentred rowCompensated columnShares columnOrdered" 10; then
    echo "VALUE sums and means over some axes on the second IR: equal to their references (lane_sum_check.py)"
else value_red=$((value_red + 1)); echo "VALUE sums and means over some axes on the second IR: RED (see $trips/value_lane_sum_check/values.log)"; fi

if value_row scatter_edge_check.py "scatterAuto scatterClamp scatterWrap scatterZero scatterEdgeDefault orderedMin orderedMax" 7; then
    echo "VALUE scatter and ordered fold kernels on the second IR: equal to their references (scatter_edge_check.py)"
else value_red=$((value_red + 1)); echo "VALUE scatter and ordered fold kernels on the second IR: RED (see $trips/value_scatter_edge_check/values.log)"; fi

# hawk's derivatives of the factorisation kernels (the LU solve's reverse, the Cholesky solve's and the triangular
# solves' reverse and forward) are written back by the writers, built natively and checked against hawk's run and NumPy.
mkdir -p "$trips/derivative"
if PYTHONPATH="$here:${PYTHONPATH:-}" "$PYTHON" derivative_check.py "$writer" "$here/$trips/derivative" "$AETHER_SRC" "$AETHER_SRC/tests/facts/cpu" "$RAPTOR_IR/rs/core/include" \
    > "$trips/derivative/values.log" 2>&1 && [ "$(grep -c 'within the bound$' "$trips/derivative/values.log")" = 20 ] \
    && ! grep -q 'OUTSIDE' "$trips/derivative/values.log"; then
    echo "VALUE derivatives written back and built natively: equal to hawk's run and NumPy's (derivative_check.py)"
else value_red=$((value_red + 1)); echo "VALUE derivatives written back and built natively: RED (see $trips/derivative/values.log)"; fi

if value_row geometry_check.py "rayHits quaternionOps" 2; then
    echo "VALUE ray and quaternion kernels on the second IR: equal to their references (geometry_check.py)"
else value_red=$((value_red + 1)); echo "VALUE ray and quaternion kernels on the second IR: RED (see $trips/value_geometry_check/values.log)"; fi

# The written texts of a clamped gather and of the edge-rule kernel, built in a normal build: a clamped read
# must clamp there too, not read outside the table.
if $CXX -std=c++20 -O1 -DAETHER_CPP_MODE "-I$RAPTOR_IR/rs/core/include" "-I$AETHER_SRC" -DROUND_TRIP_GATHER="\"$written/gather/source.h\"" \
    -DROUND_TRIP_EDGES="\"$written/tableEdges/source.h\"" round_trip_native.cpp -o "$trips/native" > "$trips/native_build.log" 2>&1 \
    && "$trips/native" > "$trips/native_values.txt" && "$PYTHON" round_trip_native_check.py "$trips/native_values.txt" > "$trips/native_check.log" 2>&1 \
    && [ "$(grep -c 'written natively: equal to the reference$' "$trips/native_check.log")" = 2 ]; then
    echo "VALUE written kernels built natively: equal to their references (round_trip_native_check.py)"
else value_red=$((value_red + 1)); echo "VALUE written kernels built natively: RED (see $trips/native_build.log, $trips/native_check.log)"; fi

different=0; [ -f "$trips/different.txt" ] && different=$(wc -l < "$trips/different.txt" | tr -d ' ')
echo "covered $covered, different $different"
if [ "$different" = 0 ] && [ "$value_red" = 0 ]; then echo "ROUND TRIP OK"; else echo "ROUND TRIP RED"; exit 1; fi
