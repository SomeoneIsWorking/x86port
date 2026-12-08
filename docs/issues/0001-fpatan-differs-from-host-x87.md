---
id: 0001
title: Software FPATAN differs from the host x87 in status and last bits
status: open
symptom: test_x87_software reports 1407 failures, all FPATAN, on an AMD Ryzen 7 5700X
state_items: [S002]
tags: [x87, transcendental, test]
created: 2026-12-08
updated: 2026-12-08
---

`test_x87_software` compares the software transcendentals against the host's own x87. On this
machine (AMD Ryzen 7 5700X, Fedora, Clang) every one of its 1407 failures is FPATAN. Most report the
same value with a different status word (for example `220` versus `3e3d`: C1 and the precision flag),
and some differ in the last digit (`2.6820772524744396761` versus `...759`). The other 9314 math
checks and the 44 storage-conversion checks pass.

It fails the same way at 243fda2 with no local change, so it predates the FLD/FSTP m80 work. Not
yet known: whether the host's FPATAN differs between Intel and AMD here, or whether the software
FPATAN is wrong.
