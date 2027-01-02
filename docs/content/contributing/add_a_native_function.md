# Add a native function end to end

A contributor how-to, not a newcomer tutorial: how a brand-new math
function — call it `foo` — becomes available to every hawk kernel, with a
host implementation, a device implementation, and a derivative rule. Five
edits across four repositories. Cross-linked from
[aether's own "adding a function" tutorial](https://amasat01.github.io/aether/).

No public seam skips this today: [`hawk.function`](../vocabulary/03_your_own_derivative)
only *composes* existing ops, and [`hawk.native`](../vocabulary/when_hawk_cant_spell_it)
differentiates only through rules you write. A genuinely new native op is this five-edit path.

## 1. aether: the host/device dispatch

`aether/math/*.h` (see `special.h` for the pattern): one macro line adds
`foo` to `aether::math`, dispatching to libm on the host and the matching
CUDA builtin on the device:

```cpp
AETHER_MATH_UNARY(foo, foof, ::foo, std::foo(x))
```

Add a `cwiseFoo` alongside it if a rank &ge; 1 value should vectorise
without scalarising first (see `CWISE_UNARY` in step 3).

## 2. The IR library: declare the op kind

In the raptor repository, `rs/core/data/core.json` holds the table of node kinds. Add `"foo"` to the list `consts.UNARY_MATH`
(which folds into `OP_KINDS`, the vocabulary the walk and the derivative-rule table both key on).

## 3. The backend libraries: the aether spelling

The library's aether wing states the spelling of every function: add a `"foo": "foo"` entry to its unary math
table (the rank-0 `aether::math::foo` spelling), and to its coefficient-wise unary table too if step 1 added a
`cwiseFoo`.

## 4. The IR library: the derivative rule

In the same file, add `foo`'s rule to `rules.unary_d`. A rule is a small tree over the operand `x`: the entry of `erf`
is the model, `"erf": ["mul", ["c", 1.1283791670955126], ["exp", ["neg", ["mul", "x", "x"]]]]`.
This is the rule every kernel calling `foo` gets automatically — the whole
point of a native op over a function with rules is that *no caller* has to supply one.

## 5. hawk: the authoring name

`hawk/trace/value.py` — `foo = _lifted("foo", "<one-line docstring>")`
exports it as a free function; `hawk/math.py` — add `"foo"` to `__all__`
so `from hawk.math import foo` works.

## 6. Let the gate prove it

`tests/test_math_namespace.py`
traces and emits *every* name in `hawk.math.__all__` — `foo` lands in
its coverage automatically, and the gate fails loudly if any of the steps
above was missed (traces but has no aether spelling, has a spelling
but no rule, and so on).

## Next

Back to [when hawk can't spell it](../vocabulary/when_hawk_cant_spell_it) for the
decision between a function with rules, `hawk.native`, and this path.
