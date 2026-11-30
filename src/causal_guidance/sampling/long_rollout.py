"""Pure NumPy continuation bookkeeping for the pinned five-slot Ctrl-World path.

The replay script initializes 24 endpoint entries, selects history indices
[0,0,-8,-6,-4,-2], then appends one generated endpoint per chunk. No model,
encoder, decoder, RNG, file I/O or device operations occur in these helpers.
CPU float32 latent arrays represent native model values; callers must verify
lossless restoration to the model dtype before inference.
"""
from __future__ import annotations

from dataclasses import dataclass
import numbers
import numpy as np

HISTORY_INDICES = (0, 0, -8, -6, -4, -2)
INITIAL_HISTORY_ENTRIES = 24
CHUNK_SLOTS = 5
CHUNK_STRIDE = 4
NOMINAL_FPS = 5


def _integer(value, name, minimum=0):
    if isinstance(value, bool) or not isinstance(value, numbers.Integral) or value < minimum:
        raise ValueError(f'{name} must be an integer >= {minimum}')
    return int(value)


def _latent(value):
    value = np.asarray(value)
    if value.shape != (1, 4, 72, 40) or value.dtype != np.float32 or not np.isfinite(value).all():
        raise ValueError('Endpoint latent must be finite float32 [1,4,72,40]')
    copied = value.copy(); copied.setflags(write=False)
    return copied


def _poses(value, *, single=False):
    value = np.asarray(value)
    valid_shape = value.shape == (7,) if single else value.ndim == 2 and value.shape[1] == 7 and len(value) > 0
    if not valid_shape or not np.issubdtype(value.dtype, np.floating) or not np.isfinite(value).all():
        raise ValueError('Requested poses must be finite floating seven-coordinate vectors')
    copied = value.copy(); copied.setflags(write=False)
    return copied


@dataclass(frozen=True)
class ContinuationState:
    """Persistent branch-local endpoint buffer; advancing returns a new object."""
    latent_endpoints: tuple
    pose_endpoints: tuple
    frame_indices: tuple[int, ...]
    start_idx: int
    chunks_completed: int = 0


def _check_state(state):
    if not isinstance(state, ContinuationState):
        raise TypeError('Expected ContinuationState')
    _integer(state.start_idx, 'start_idx')
    completed = _integer(state.chunks_completed, 'chunks_completed')
    expected = INITIAL_HISTORY_ENTRIES + completed
    if any(len(items) != expected for items in (state.latent_endpoints, state.pose_endpoints, state.frame_indices)):
        raise ValueError('Continuation buffer must append exactly one endpoint per completed chunk')
    frames = (state.start_idx,) * INITIAL_HISTORY_ENTRIES + tuple(state.start_idx + CHUNK_STRIDE * (i + 1) for i in range(completed))
    if state.frame_indices != frames:
        raise ValueError('Endpoint frame indices are discontinuous')


def initialize_branch(initial_latent, initial_pose, start_idx):
    start_idx = _integer(start_idx, 'start_idx')
    latent, pose = _latent(initial_latent), _poses(initial_pose, single=True)
    return ContinuationState((latent,) * INITIAL_HISTORY_ENTRIES,
        (pose,) * INITIAL_HISTORY_ENTRIES, (start_idx,) * INITIAL_HISTORY_ENTRIES, start_idx)


def timeline(start_idx, chunks, available_frames):
    """Native 5-FPS nominal timestamps, rejecting source-exhaustion padding."""
    start_idx = _integer(start_idx, 'start_idx')
    chunks = _integer(chunks, 'chunks', 1)
    available_frames = _integer(available_frames, 'available_frames', 1)
    final_index = start_idx + CHUNK_STRIDE * chunks
    if final_index >= available_frames:
        raise ValueError('Requested horizon exceeds recorded poses/frames; padding is forbidden')
    chunk_rows, frame_map = [], []
    for chunk in range(chunks):
        indices = list(range(start_idx + CHUNK_STRIDE * chunk, start_idx + CHUNK_STRIDE * chunk + CHUNK_SLOTS))
        kept = list(range(CHUNK_SLOTS)) if chunk == 0 else list(range(1, CHUNK_SLOTS))
        chunk_rows.append({'chunk_index': chunk, 'processed_frame_indices': indices,
            'kept_slots': kept, 'dropped_current_slot': chunk > 0})
        for slot in kept:
            frame_map.append({'output_frame': len(frame_map), 'chunk_index': chunk, 'slot': slot,
                'processed_frame_index': indices[slot],
                'nominal_relative_seconds': (indices[slot] - start_idx) / NOMINAL_FPS})
    return {'start_idx': start_idx, 'chunk_count': chunks, 'available_frames': available_frames,
        'frame_count': CHUNK_STRIDE * chunks + 1, 'final_processed_frame_index': final_index,
        'nominal_fps': NOMINAL_FPS, 'nominal_span_seconds': CHUNK_STRIDE * chunks / NOMINAL_FPS,
        'playback_duration_seconds': (CHUNK_STRIDE * chunks + 1) / NOMINAL_FPS,
        'physical_timing_verified': False, 'stitching_policy': 'first_chunk_all5_then_later_slots1_to4',
        'upstream_display_difference': 'Upstream retains each earlier chunk slots0_to3 and all final slots; this export retains the first-arriving overlap endpoint instead.',
        'chunks': chunk_rows, 'frame_map': frame_map}


def make_pose_sequences(full_recorded_states, start_idx, chunks):
    states = _poses(full_recorded_states)
    mapping = timeline(start_idx, chunks, len(states))
    replay = states[mapping['start_idx']:mapping['final_processed_frame_index'] + 1].copy()
    hold = np.repeat(replay[:1], len(replay), axis=0)
    return {'replay': replay, 'hold': hold}


def prepare_chunk(state, requested_states, chunk_index):
    """Return independent copies of each branch's current/history/action inputs."""
    _check_state(state); chunk_index = _integer(chunk_index, 'chunk_index')
    if chunk_index != state.chunks_completed:
        raise ValueError('Chunk index must equal the number of generated endpoints')
    states = _poses(requested_states)
    offset = CHUNK_STRIDE * chunk_index
    if offset + CHUNK_SLOTS > len(states):
        raise ValueError('Five requested poses required without padding')
    if states.dtype != state.pose_endpoints[-1].dtype:
        raise ValueError('Pose dtype changed across continuation')
    if not np.array_equal(states[offset], state.pose_endpoints[-1]):
        raise ValueError('Current requested pose does not match previous endpoint pose')
    indices = tuple(i if i >= 0 else len(state.latent_endpoints) + i for i in HISTORY_INDICES)
    history = np.stack([state.latent_endpoints[i][0] for i in indices], axis=0)[None]
    poses = np.concatenate([np.stack([state.pose_endpoints[i] for i in indices]), states[offset:offset + CHUNK_SLOTS]], axis=0)
    return {'condition_latents': state.latent_endpoints[-1].copy(), 'history_latents': history,
        'requested_poses': poses, 'chunk_index': chunk_index,
        'history_buffer_indices': list(indices),
        'history_frame_indices': [state.frame_indices[i] for i in indices],
        'current_frame_index': state.start_idx + offset,
        'predicted_frame_indices': list(range(state.start_idx + offset, state.start_idx + offset + CHUNK_SLOTS))}


def append_endpoint(state, endpoint_latent, endpoint_pose, chunk_index):
    """Append the requested final pose and generated final latent, exactly once."""
    _check_state(state); chunk_index = _integer(chunk_index, 'chunk_index')
    if chunk_index != state.chunks_completed:
        raise ValueError('Endpoint must advance exactly the current chunk')
    latent, pose = _latent(endpoint_latent), _poses(endpoint_pose, single=True)
    if pose.dtype != state.pose_endpoints[-1].dtype:
        raise ValueError('Pose dtype changed across continuation')
    return ContinuationState(state.latent_endpoints + (latent,), state.pose_endpoints + (pose,),
        state.frame_indices + (state.start_idx + CHUNK_STRIDE * (chunk_index + 1),),
        state.start_idx, chunk_index + 1)


def pack_endpoint(latents):
    """Pack only the final slot in official external0/external1/wrist height order."""
    latents = np.asarray(latents)
    if latents.shape != (3, 5, 4, 24, 40) or latents.dtype != np.float32 or not np.isfinite(latents).all():
        raise ValueError('Chunk latents must be finite float32 [3,5,4,24,40]')
    return np.concatenate([latents[view, -1] for view in range(3)], axis=1)[None].copy()


def stitch_chunks(chunks):
    """Preserve chunk0 and every first-arriving endpoint; record new slot0 seams.

    Works on native arrays shaped [3,5,...]. No interpolation, redecoding, clamp,
    repetition or temporal smoothing occurs. Every original chunk stays unchanged.
    """
    if not chunks:
        raise ValueError('At least one chunk is required')
    arrays = [np.asarray(x) for x in chunks]
    first = arrays[0]
    if first.ndim < 3 or first.shape[:2] != (3, CHUNK_SLOTS):
        raise ValueError('Expected chunk arrays in [3,5,...] layout')
    if not (np.issubdtype(first.dtype, np.floating) or np.issubdtype(first.dtype, np.integer)):
        raise ValueError('Chunk values must be real numeric arrays')
    for value in arrays:
        if value.shape != first.shape or value.dtype != first.dtype or not np.isfinite(value).all():
            raise ValueError('Chunk shapes, dtypes and finite values must match')
    result = np.concatenate([first] + [x[:, 1:] for x in arrays[1:]], axis=1)
    seams = []
    for chunk in range(1, len(arrays)):
        old, new = arrays[chunk - 1][:, -1], arrays[chunk][:, 0]
        difference = np.abs(new.astype(np.float64) - old.astype(np.float64))
        seams.append({'earlier_chunk': chunk - 1, 'later_chunk': chunk,
            'kept_overlap_source': {'chunk_index': chunk - 1, 'slot': 4},
            'dropped_overlap_source': {'chunk_index': chunk, 'slot': 0},
            'exact_equal': bool(np.array_equal(old, new)), 'max_abs': float(difference.max()),
            'mean_abs': float(difference.mean()),
            'per_view': [{'view': v, 'exact_equal': bool(np.array_equal(old[v], new[v])),
                'max_abs': float(difference[v].max()), 'mean_abs': float(difference[v].mean())} for v in range(3)]})
    return result, seams
