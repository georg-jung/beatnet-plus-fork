# `bench` — compute instrumentation for the BeatNet+ particle filter

This branch sits on top of `fix/pf-particle-population-leak` (upstream PR #3) and adds
measurement tooling only. **Nothing here is proposed upstream** — the PR's value is that it
is two lines reviewable by inspection, so it stays free of benchmark code.

`bench_pf_decode.py` measures the released cascade and the repaired one under one protocol.
Which implementation runs is decided by `PYTHONPATH`, never by a flag, and the script prints
the module file and git revision it actually imported:

```bash
# repaired (this branch)
PYTHONPATH=$PWD/src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python bench/bench_pf_decode.py --mode decode --acts-dir ~/warehouse/gtzan --stems tracks.txt

# released, bugs intact (a worktree at the PR's merge base)
git worktree add ../beatnet-plus-released $(git merge-base main fix/pf-particle-population-leak)
PYTHONPATH=../beatnet-plus-released/src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python bench/bench_pf_decode.py --mode decode --acts-dir ~/warehouse/gtzan --stems tracks.txt
```

Modes: `decode` (timing), `dump` (beat lists for cross-implementation conformance), `count`
(structural op inventory — branch entries, injection events, populations), `longrun` (cost
and population as a function of stream length).

Input is cached activations (`<stem>.acts.f32`, little-endian float32 pairs), so no audio
decoding or CRNN inference is timed and every arm sees byte-identical network output.
