#!/usr/bin/env python3
"""Fresh-pretrained XR-1 Last-1 hybrid Muon 48k experiment.

Reuses the verified 48k training runner, deterministic sampler,
motion loss, compact checkpoints and exact replay implementation.

Only the optimizer profile and experiment identity are changed.
"""

from tools import run_natural_longrun as original

CONTROL = "natural_adamw_l1"
MODEL = "motion_muon_l1"

assert original.MODEL == CONTROL

control = original.base.PROFILE_NAMES[CONTROL]

assert control["kind"] == "adamw_control"
assert control["last_n"] == 1
assert control["sampler"] == "natural"
assert control["adamw_lr"] == 1e-5

assert MODEL not in original.base.PROFILE_NAMES

profile = dict(control)

profile.update(
    name=MODEL,
    kind="hybrid_muon",
    adamw_lr=2e-5,
    muon_lr=7.5e-5,
    last_n=1,
    sampler="natural",
)

original.base.PROFILE_NAMES[MODEL] = profile
original.MODEL = MODEL

if __name__ == "__main__":
    print(
        "XR1_MUON48_WRAPPER=PASS "
        "init=released_pretrained "
        "last_n=1 "
        "optimizer=hybrid_muon "
        "muon_lr=7.5e-5 "
        "adamw_lr=2e-5 "
        "sampler=verified_motion_70_10_10_10 "
        "steps=48284",
        flush=True,
    )

    original.main()
