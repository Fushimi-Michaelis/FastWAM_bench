"""Check D3 training statistics and episode split isolation without model weights."""
from types import SimpleNamespace

import pytest
import torch

from fastwam.datasets.lerobot.d3 import D3LeRobotDataset, D3VideoDataset


def test_statistics_weight_frames_across_tasks():
    rows = torch.arange(4 * 55, dtype=torch.float32).reshape(4, 55)
    rows[:, -1] = 7
    episodes = [
        {"action": part, "observation.state": -2 * part}
        for part in (rows[:1], rows[1:])
    ]
    source = SimpleNamespace(num_episodes=2, get_episode_data=episodes.__getitem__)
    dataset = object.__new__(D3LeRobotDataset)
    dataset.multi_dataset = source
    stats = dataset.get_dataset_stats(preprocessor=None)
    for group, expected in (("action", rows), ("state", -2 * rows)):
        torch.testing.assert_close(stats[group]["default"]["global_mean"], expected.mean(0))
        torch.testing.assert_close(stats[group]["default"]["global_std"], expected.std(0, unbiased=False))


def test_validation_rejects_training_root(tmp_path):
    with pytest.raises(ValueError, match="distinct directories"):
        D3VideoDataset([str(tmp_path)], training_dirs=[str(tmp_path / ".")])
