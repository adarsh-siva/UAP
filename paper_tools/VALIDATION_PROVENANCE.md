# Metric validation provenance

This change ports the duplicate-reading check from `paper-repro/repro/tools.py`
in the supplied `repro-pipeline-2026-12-11.zip` into Team 4's
`paper_tools/spec_validation_tools.py`.

Before comparing a reproduced metric with its paper value, `validate_metric`
checks whether another reproduced metric uses the same log, regex, section
anchor, occurrence, output file, and effective command. If so, it returns ERROR
with the other metric's name, rather than counting the same extraction as an
independent result. The check does not compare numerical equality: distinct
metrics can legitimately have equal values.

For example, before-defense ACC and after-defense ACC must not both use the
same unqualified `ACC` pattern and occurrence from one run. Select their
respective sections or occurrences, or run the appropriate evaluation command.

The port ignores records without a log path: missing provenance is not evidence
that two records came from the same log. Existing absolute and relative
tolerance rules are unchanged. The guard detects identical extraction rules;
different regexes that accidentally select the same number still require manual
review of `matched_line` and the saved output.

## Validation

Run in the normal project environment:

```sh
python -m pytest -q paper_tools/tests/test_duplicate_readings.py paper_tools/tests/test_spec_validation_tools.py
```

Six new regression functions cover duplicate readings, different logs,
different extraction settings, missing log metadata, metrics not yet reproduced,
and existing error cases. During preparation, these six functions passed in an
isolated dependency-free harness executing the actual core function definitions.
Python compilation also passed. The complete pytest and LangChain integration
suite was not run in the preparation environment because pytest, PyYAML and
LangChain were unavailable. No paper experiments were rerun for this change.

## Attribution

The underlying guard is adapted from the supplied team pipeline archive.
This contribution integrates it into Aniketh's assigned validation module and
adds regression coverage; it does not claim sole authorship of the archive or
other teams' tools.
