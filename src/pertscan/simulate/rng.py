"""Independent RNG streams, one per design axis.

THE STREAM TUPLE IS APPEND-ONLY. ``make_streams`` does ``SeedSequence(seed).spawn(len(NAMES))``
and hands out children positionally, so reordering, inserting or REMOVING a name re-keys every
later stream and silently changes every dataset the simulator has ever produced.

That matters more than it looks: ``balance_signs`` never actually draws from its ``signs``
stream. Deleting the "unused" name is the single most tempting cleanup here, and it would move
``thin`` from child 5 to child 4 and change every count. ``test_stream_names_are_frozen``
exists to stop exactly that.
"""
from __future__ import annotations

import hashlib
import json

import numpy as np

#: one independent generator per design axis, so varying one axis cannot perturb another.
#: APPEND ONLY -- see the module docstring.
STREAM_NAMES = ("arms", "sizes", "penetrance", "genes", "signs", "thin")

def make_streams(master_seed):
    """One independent Generator per design axis, spawned from a single master seed."""
    children = np.random.SeedSequence(master_seed).spawn(len(STREAM_NAMES))
    return {name: np.random.default_rng(sq) for name, sq in zip(STREAM_NAMES, children)}


def stream_fingerprint(streams):
    """Per-stream state digest, recorded into ``meta`` so a diverged run is diagnosable later."""
    return {name: hashlib.blake2b(
        json.dumps(gen.bit_generator.state, sort_keys=True, default=str).encode(),
        digest_size=8).hexdigest()
        for name, gen in streams.items()}
