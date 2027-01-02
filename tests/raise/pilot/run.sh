#!/bin/sh
# The pilot: a gravity model written in the numerics library's vocabulary, raised, run and compared with NumPy.
#
# needs   PYTHON  an interpreter that imports hawk with a cpu backend (raising needs the library's raise door)
#         AERIE_AETHER_SRC  the folder holding the library's aether/ headers, for the native builds of the costs
# option  COSTS=1 also measures the cost of the written derivatives and checks the cost row: the early-exit harmonics cost
#         follows the loaded degree (a few minutes; a red row fails the run)
# Prints one LEG line per value check and one NOT EXPRESSIBLE line per construct the path does not express; the
# NOT EXPRESSIBLE lines are counted and do not fail the run.
#
# A count known only at run time (a degree or order read from a table header): write loops that leave early, a `for`
# bounded by a constant maximum with `if (n > count) break;`, or `while (aether::bounded(condition, maximum))`, and
# carry every recurrence as a traced value. The cost then follows the loaded count. The alternative, running to the
# declared maximum and switching terms off with a mask, costs the maximum whatever is loaded, and a model declared to
# degree 70 also outgrows the compile memory cap of the hawk build. A loop that leaves early cannot subscript an array with its index
# (the index stays traced), so the harmonic sum carries its columns instead; `harmonicGravityBounded` in gravity.h is
# the worked case, and COSTS=1 prints the measured difference.
# Exits non-zero when a leg is red or no leg ran.
cd "$(dirname "$0")" || exit 2
: "${PYTHON:?set PYTHON to an interpreter that imports hawk with a cpu backend}"
mkdir -p out
"$PYTHON" pilot_check.py > out/pilot.log 2>&1
status=$?
cat out/pilot.log
passed=$(grep -c '^LEG .*: PASS' out/pilot.log)
gaps=$(grep -c '^NOT EXPRESSIBLE' out/pilot.log)
if [ "${COSTS:-0}" = 1 ]; then
    "$PYTHON" costs.py > out/costs.log 2>&1 || status=1
    cat out/costs.log
fi
echo "pilot: $passed legs pass, $gaps constructs not expressible"
[ "$status" = 0 ] && [ "$passed" -gt 0 ]
