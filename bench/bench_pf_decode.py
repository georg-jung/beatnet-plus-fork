#!/usr/bin/env python3
"""Decoder-only measurements for the BeatNet+ particle filter.

Which implementation runs is decided by PYTHONPATH, not by a flag: point it at
this checkout's `src` for the repaired cascade, or at a worktree of the merge
base for the released one. The script records the module file it actually
imported so a result can never be mis-attributed.

Everything runs on *cached* activations (`<stem>.acts.f32`, little-endian
float32 pairs), so no audio decoding or CRNN inference is timed and every arm
sees byte-identical network output.

Modes
-----
decode   Time `particle_filter_cascade.process()` per stem and arm.
dump     Write `<stem>.<variant>.beats.txt` (`time type conf`) for conformance
         comparison against another implementation's dumps.
count    Structural op inventory: how many frames enter each branch, how often
         correction injection fires, and the particle populations. Instrumented
         (module-level densities functions are wrapped to count their calls), so
         it is deliberately a separate run from `decode` -- nothing timed here.
longrun  One stem's activations looped to an arbitrary duration, fed in blocks,
         reporting per-block cost and population. The loop point is a
         discontinuity, so the decoded beats are meaningless: this measures cost
         dynamics only.

Usage
-----
  PYTHONPATH=~/beatnet-plus-fork/src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
      python bench/bench_pf_decode.py --mode decode \
      --acts-dir ~/warehouse/gtzan --stems tracks.txt --repeats 3
"""
import argparse
import glob
import os
import subprocess
import sys
import time

import numpy as np

import BeatNetPlus.particle_filtering_cascade as pfc
from BeatNetPlus.particle_filtering_cascade import particle_filter_cascade

# Upstream's own thresholds, read here only to label counter output.
BEAT_INJECT_THRESHOLD = 0.8
DOWN_INJECT_THRESHOLD = 0.7


def impl_provenance():
    """The imported cascade's file and, if it sits in a git tree, its revision."""
    path = os.path.abspath(pfc.__file__)
    rev = "unknown"
    try:
        rev = subprocess.run(
            ["git", "-C", os.path.dirname(path), "rev-parse", "HEAD"],
            capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        pass
    return path, rev


def load_acts(path):
    return np.fromfile(path, dtype="<f4").reshape(-1, 2)


def parse_arm(spec):
    """`pf` or `pf_b<beat>_d<down>` -> (beat population, downbeat population)."""
    if spec == "pf":
        return 1500, 250
    if not spec.startswith("pf_b") or "_d" not in spec:
        raise ValueError(f"unknown arm {spec!r} (want pf or pf_b<N>_d<M>)")
    beat, down = spec[len("pf_b"):].split("_d", 1)
    return int(beat), int(down)


def make_cascade(beat, down, seed):
    """A fresh cascade with the RNG placed exactly where the Rust port places
    it (`PfConfig { seed }`), so per-track results are comparable run to run.
    Upstream seeds once at import and lets the stream run on; reseeding here is
    the only way a per-track conformance check can mean anything."""
    if seed is not None:
        np.random.seed(seed)
    return particle_filter_cascade(
        beats_per_bar=[], particle_size=beat, down_particle_size=down,
        fps=50, plot=[], mode="online")


def stems_for(acts_dir, stems_file):
    if stems_file:
        with open(os.path.expanduser(stems_file), encoding="utf-8") as handle:
            return [l.strip() for l in handle
                    if l.strip() and not l.startswith("#")]
    return sorted(os.path.basename(p)[:-len(".acts.f32")]
                  for p in glob.glob(os.path.join(acts_dir, "*.acts.f32")))


def mode_decode(args, stems, arms):
    print("kind,stem,arm,repeat,seconds,frames")
    for i, stem in enumerate(stems):
        acts = load_acts(os.path.join(args.acts_dir, f"{stem}.acts.f32"))
        frames = len(acts)
        kind = "warmup" if i == 0 else "decode"
        for name, (beat, down) in arms:
            for repeat in range(args.repeats):
                est = make_cascade(beat, down, args.seed)
                t = time.perf_counter()
                out = est.process(acts)
                secs = time.perf_counter() - t
                assert out is not None
                print(f"{kind},{stem},{name},{repeat},{secs:.9f},{frames}",
                      flush=True)


def mode_dump(args, stems, arms):
    os.makedirs(args.dump_dir, exist_ok=True)
    for stem in stems:
        acts = load_acts(os.path.join(args.acts_dir, f"{stem}.acts.f32"))
        for name, (beat, down) in arms:
            est = make_cascade(beat, down, args.seed)
            path = est.process(acts)
            out = os.path.join(args.dump_dir, f"{stem}.{name}.beats.txt")
            with open(out, "w", encoding="utf-8") as handle:
                for t, typ in path:
                    handle.write(f"{t:.4f} {int(typ)} 1.0000\n")
            print(f"wrote {out} ({len(path)} beats)", flush=True)


def mode_count(args, stems, arms):
    """Structural op inventory, by wrapping three module-level callables.

    The wrappers exploit the fixed order inside one frame of `process()`:

        [downbeat branch, only when the beat gate opens]
            motion: one `np.random.choice(..., 1, p=...)` per last-state particle
            `down_densities(both_activations[i], ...)`   <- exactly one call
            `universal_resample(down_particles, ...)`    <- exactly one call
        [beat branch, every frame]
            motion: one `np.random.choice(..., 1, p=...)` per last-state particle
            `beat_densities(activations[i], ...)`        <- exactly one call
            `universal_resample(particles, ...)`         <- only when act > 0.1

    So a draw counter that is flushed by whichever densities function is reached
    next attributes the Python-level motion loop exactly, and a flag set by that
    same call attributes the resample that follows it. Each densities function
    also receives its own frame's activations, which is what makes the injection
    counts exact without any knowledge of the surrounding control flow.

    Nothing here is timed: the wrappers cost more than what they measure.
    """
    print("kind,stem,arm,frames,beat_frames,beat_injections,down_blocks,"
          "down_injections,beat_motion_draws,down_motion_draws,beat_resamples,"
          "down_resamples,beat_pop_sum,down_pop_sum,beat_pop_end,down_pop_end")
    real_beat = pfc.beat_densities
    real_down = pfc.down_densities
    real_resample = pfc.universal_resample
    real_choice = np.random.choice
    tally = {}
    state = {"pending_draws": 0, "branch": None}

    def counting_choice(a, size=None, replace=True, p=None):
        # The motion loops are the only `p=`-weighted single draws; the trim
        # step uses `replace=False` and no `p`.
        if p is not None and size == 1:
            state["pending_draws"] += 1
        return real_choice(a, size=size, replace=replace, p=p)

    def counting_beat(observations, om, st):
        tally["beat_frames"] += 1
        tally["beat_motion_draws"] += state["pending_draws"]
        state["pending_draws"] = 0
        state["branch"] = "beat"
        if observations > BEAT_INJECT_THRESHOLD:
            tally["beat_injections"] += 1
        return real_beat(observations, om, st)

    def counting_down(observations, om, st):
        tally["down_blocks"] += 1
        tally["down_motion_draws"] += state["pending_draws"]
        state["pending_draws"] = 0
        state["branch"] = "down"
        if observations[1] > DOWN_INJECT_THRESHOLD:
            tally["down_injections"] += 1
        return real_down(observations, om, st)

    def counting_resample(particles, weights):
        tally[f"{state['branch']}_resamples"] += 1
        tally[f"{state['branch']}_pop_sum"] += len(particles)
        return real_resample(particles, weights)

    pfc.beat_densities = counting_beat
    pfc.down_densities = counting_down
    pfc.universal_resample = counting_resample
    np.random.choice = counting_choice
    try:
        for stem in stems:
            acts = load_acts(os.path.join(args.acts_dir, f"{stem}.acts.f32"))
            for name, (beat, down) in arms:
                tally.update(beat_frames=0, beat_injections=0, down_blocks=0,
                             down_injections=0, beat_motion_draws=0,
                             down_motion_draws=0, beat_resamples=0,
                             down_resamples=0, beat_pop_sum=0, down_pop_sum=0)
                state["pending_draws"] = 0
                state["branch"] = None
                est = make_cascade(beat, down, args.seed)
                est.process(acts)
                print(f"count,{stem},{name},{len(acts)},"
                      f"{tally['beat_frames']},{tally['beat_injections']},"
                      f"{tally['down_blocks']},{tally['down_injections']},"
                      f"{tally['beat_motion_draws']},{tally['down_motion_draws']},"
                      f"{tally['beat_resamples']},{tally['down_resamples']},"
                      f"{tally['beat_pop_sum']},{tally['down_pop_sum']},"
                      f"{len(est.particles)},{len(est.down_particles)}",
                      flush=True)
    finally:
        pfc.beat_densities = real_beat
        pfc.down_densities = real_down
        pfc.universal_resample = real_resample
        np.random.choice = real_choice


def mode_longrun(args, stems, arms):
    stem = args.stem or stems[0]
    base = load_acts(os.path.join(args.acts_dir, f"{stem}.acts.f32"))
    # Honour the requested duration even when it is shorter than one block --
    # rounding up to a full block would report a longer run than was asked for.
    total = int(round(args.minutes * 60 * 50))
    if total < 1:
        sys.exit("FATAL: --minutes must request at least one frame")
    reps = -(-total // len(base))
    acts = np.tile(base, (reps, 1))[:total]
    print("kind,arm,block,frames_done,seconds,beat_pop,down_pop")
    for name, (beat, down) in arms:
        # warm the code paths so block 0 is steady-state, not first-touch
        make_cascade(beat, down, args.seed).process(acts[:args.block_frames])
        est = make_cascade(beat, down, args.seed)
        done = 0
        block = 0
        while done < len(acts):
            end = min(done + args.block_frames, len(acts))
            t = time.perf_counter()
            est.process(acts[done:end])
            secs = time.perf_counter() - t
            done = end
            print(f"longrun,{name},{block},{done},{secs:.9f},"
                  f"{len(est.particles)},{len(est.down_particles)}", flush=True)
            block += 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="decode",
                    choices=["decode", "dump", "count", "longrun"])
    ap.add_argument("--acts-dir", required=True)
    ap.add_argument("--stems")
    ap.add_argument("--stem", help="longrun: which stem to loop")
    ap.add_argument("--arms", default="pf")
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--seed", type=int, default=1,
                    help="numpy seed set before each cascade (use -1 to leave "
                         "upstream's import-time seeding alone)")
    ap.add_argument("--dump-dir")
    ap.add_argument("--minutes", type=float, default=10.0)
    ap.add_argument("--block-frames", type=int, default=1500)
    args = ap.parse_args()

    args.acts_dir = os.path.expanduser(args.acts_dir)
    if args.seed is not None and args.seed < 0:
        args.seed = None
    if args.mode == "dump" and not args.dump_dir:
        ap.error("--dump-dir is required for --mode dump")

    path, rev = impl_provenance()
    print(f"meta,impl,{path}")
    print(f"meta,impl_rev,{rev}")

    stems = stems_for(args.acts_dir, args.stems)
    if not stems:
        sys.exit(f"FATAL: no activation files under {args.acts_dir}")
    arms = [(name.strip(), parse_arm(name.strip()))
            for name in args.arms.split(",") if name.strip()]

    {"decode": mode_decode, "dump": mode_dump,
     "count": mode_count, "longrun": mode_longrun}[args.mode](args, stems, arms)


if __name__ == "__main__":
    main()
