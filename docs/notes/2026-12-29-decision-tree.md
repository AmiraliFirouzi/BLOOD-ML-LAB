# 2026-12-29: Decision Tree Implementation Notes on Blood 0.0.26

Short notes from implementing `ml/decision_tree.blood`, its tests, and the four-language
benchmark on Blood 0.0.26.

- **Recursive enums without `Box`.** `TreeNode.Split` can hold `left: TreeNode` and
  `right: TreeNode` directly; Blood accepts the recursive enum definition and
  construction without an explicit `Box`, even though the generics guide mentions
  `Box` for recursive structs. The resulting tree walks and drops cleanly in tests and
  the benchmark.
- **Namespace-wide helper names.** Test files in `namespace ml` share one namespace, so
  a helper named `fit_fails` or `approx` collides with helpers in other algorithm test
  files (`duplicate_definition` at load time). New test helpers use algorithm-specific
  prefixes (`dt_*`, `dt_pipeline_*`).
- **`?` on `Option` inside tests.** Using `option?` inside a test that returns unit is
  rejected with `type_mismatch` because `?` attempts to propagate the empty variant;
  `Option` extraction in tests uses `match` or assertion helpers. `?` on a fallible
  call inside a test is accepted and fails the test with that error.
- **Checked integer errors.** `checked_mul` / `checked_add` raise `std.Overflow`; mapping
  them to a local error enum requires `try { value.checked_mul(...)? } catch { std.Overflow => { fail .Overflow } }`.
  The explicit catch arms satisfy the lint rule against silent catches.
- **Test coverage.** The 14 new tests (9 unit, 4 comprehensive, 1 integration) pass natively
  and on the VM engine; `blood lint` reports 0 findings. Exact rational split comparisons
  and all 10 depth-sweep rows agree bit-for-bit across Blood, C, Python, and NumPy.
