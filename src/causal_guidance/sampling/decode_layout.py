"""Temporal decoder call plans. These index tests do not validate real videos."""
from collections import namedtuple

Frame = namedtuple("Frame", "branch clip view time")


def decode_chunks(branches, clips, views, frames, chunk_size, policy="sequence_safe"):
    """Return frame labels in each decoder call; each call is one sequence.

    Layout is explicitly branch, clip, view, time. The legacy policy flattens
    view/time within each branch/clip before chunking, solely as a diagnostic.
    No tensor, VAE invocation, or implicit packed-view convention is assumed.
    """
    if any(not isinstance(n, int) or isinstance(n, bool) or n < 1 for n in (branches, clips, views, frames, chunk_size)):
        raise ValueError("layout dimensions and chunk_size must be positive integers")
    if policy not in ("sequence_safe", "legacy_upstream"):
        raise ValueError("unknown decoding policy")
    chunks = []
    for branch in range(branches):
        for clip in range(clips):
            if policy == "sequence_safe":
                sequences = [[Frame(branch, clip, view, time) for time in range(frames)] for view in range(views)]
            else:
                sequences = [[Frame(branch, clip, view, time) for view in range(views) for time in range(frames)]]
            for sequence in sequences:
                chunks.extend(tuple(sequence[i:i + chunk_size]) for i in range(0, len(sequence), chunk_size))
    return chunks


def validate_sequence_safe(chunks):
    """Fail if a decoder call mixes a camera, branch, or clip boundary."""
    for chunk in chunks:
        if not chunk or len({(f.branch, f.clip, f.view) for f in chunk}) != 1:
            raise ValueError("temporal decoder call crosses a sequence boundary")
        if any(b.time != a.time + 1 for a, b in zip(chunk, chunk[1:])):
            raise ValueError("temporal decoder call has nonconsecutive frames")
    return True
