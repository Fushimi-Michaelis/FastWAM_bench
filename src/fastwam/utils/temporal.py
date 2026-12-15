"""Align action steps with the temporal latents of the Wan video VAE."""

import math


def validate_action_video_alignment(action_steps: int, video_frames: int, temporal_factor: int = 4) -> None:
    intervals = video_frames - 1
    if temporal_factor <= 0 or intervals <= 0 or intervals % temporal_factor:
        raise ValueError(f"Cannot encode {video_frames} frames with temporal factor {temporal_factor}")
    # The first latent encodes the current observation. Each subsequent latent
    # spans temporal_factor video intervals and must align to whole action steps.
    if action_steps <= 0 or action_steps % (intervals // temporal_factor):
        raise ValueError(f"Cannot align {action_steps} actions with {intervals // temporal_factor} latent intervals")


def video_sample_indices(num_frames: int, ratio: float) -> list[int]:
    """Sample both endpoints and round intermediate timestamps to the nearest observation."""
    steps = num_frames - 1
    if not math.isfinite(ratio) or ratio < 1 or steps % ratio:
        raise ValueError(f"Cannot sample {steps} intervals with action/video ratio {ratio}")
    intervals = int(steps / ratio)
    validate_action_video_alignment(steps, intervals + 1)
    return [round(i * ratio) for i in range(intervals + 1)]
