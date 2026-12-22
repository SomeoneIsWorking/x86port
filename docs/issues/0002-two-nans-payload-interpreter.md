---
id: 0002
title: The interpreter keeps another NaN payload than the host when two NaNs meet
status: open
symptom: a random x87 program ends with a NaN whose sign or payload differs between the engines
state_items: [S002, S004]
tags: [x87, nan, interpreter]
created: 2026-12-22
updated: 2026-12-22
---

An x87 operation whose two operands are both NaN keeps one of them: the one with the larger
significand. The x64 backend runs the host's own instruction, so it follows that rule by
construction. The interpreter sometimes keeps the other one, or the other sign.

It shows in about one random program in a million: `test_jit_x64_x87`'s random programs, seeded
with 11, 12, 13 and 14 and run to 1.5 million each, stop on it at programs 248746, 987161, 1303669
and 969788. The test's own seed and 60,000 programs do not reach it. In every case both engines hold
a NaN; no number differs. It fails the same way at 7163582.

Not yet known: which operation. Its operands' order as the compiler emits it in the interpreter is
the first thing to look at, FDIVR and FSUBR among them.
