# BurstQPO repository instructions

## Documentation synchronization is mandatory

`docs/USER_GUIDE.md` is the single complete user manual for this repository. Every change to a public function, class, method, property, alias, parameter, default value, return value, exception, saved field, import path, plotting option, or analysis workflow must update the corresponding numbered section of `docs/USER_GUIDE.md` in the same change.

For every new public capability:

1. Add it to the table of contents when it introduces a new module or topic.
2. Document its exact signature, input shape and units, every parameter and default, return type and fields, important exceptions, statistical interpretation, and common pitfalls.
3. Add or update a copyable example in chapter 19.
4. Update the API quick index in chapter 18 and the source-to-document map in chapter 20.
5. Update `README.md` when the high-level feature list or quick-start workflow changes.
6. Add or update tests for the behavior and run the documentation coverage test.

Do not merge or describe a public API change as complete when its documentation is stale. Purely private names beginning with `_` do not require their own user-facing API entry, but user-visible behavior caused by a private implementation change still requires updating the relevant public section.

Before finishing a change, run:

```powershell
uv run python -m pytest -q
```

At minimum, `tests/test_documentation.py` must pass. This test is a coverage guard, not a substitute for checking that descriptions and examples are semantically correct.
