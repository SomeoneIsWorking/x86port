---
id: 0003
title: Code prepared ahead of play, on the player's device
status: planned
created: 2026-12-24
---

A phase before play, as a static recompilation has one, but with this translator and without making or compiling C. On the
player's own device, from the player's own files, the game's code is translated ahead of time and the result kept. With
time to spare, whole functions can be optimised across their blocks, which a translation made during play cannot afford, so
it can raise steady speed and not only remove the first seconds' translation. The JIT stays for everything the phase did not
find.

Nothing here is built before the measurements below; the replay (tools/slice) and the plain wastes it shows come first,
since each gain there also goes into prepared code.

Parked on 2026-12-24. X-Men 2, the first candidate, already runs well on every device it was tried on, and translating costs it 6 to
10 microseconds a block with no slow frame traced to it. The plan comes back if Borderlands 2 is shown to lose real time to
translating; until then its measurements are not made either.

## What to prepare: a play record

One file per game version, made from our own runs and shipped with the port. It holds addresses, counts and facts, never a
byte of the game: the functions reached, how hot each is, and what was seen while playing, such as a call that always has
one target or a mode that never changes. A fact is a hint that prepared code checks, not a promise.

- It is collected from play that happens anyway, on every device of ours. So recording has to be cheap enough to leave on in
  our own builds. Players' copies record and send nothing.
- Files of several sessions merge into one.
- Hot functions get the heavy optimisation first and the rest the ordinary translation, so the phase stays short on a phone.

## To settle

- When kept code is void: another version of the port, of the game's file, another processor, or a mod. It is made again.
- Code that the game loads or changes while it runs, and native overrides switched on or off.
- Time and size on a phone, a progress bar, and playing at once when the player skips it.
- jit-common's docs/migration.md forbids producing object code at install time. The rule was made against generated C; if this
  goes ahead it is reworded.

## The optimiser

Either our own passes over a whole function, or LLVM's optimiser. LLVM costs package size, memory and compile time per
function, and would make play stutter if it ran during it on the game's own cores; in this phase, or on a low-priority thread
for the few hottest functions while the first translation keeps running, it would not. Our own passes may give most of the
gain for much less.

## Measurements that decide it, without a game

1. One hot function of a recorded slice through LLVM offline: how much faster, and how long it takes to compile on a phone's kind
   of core.
2. X-Men's code from one recorded run: how long the phase takes on one core and on four, how large the result is, and what whole
   functions gain over blocks.
