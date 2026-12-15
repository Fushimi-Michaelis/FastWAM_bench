"""Check D3 training statistics and episode split isolation without model weights."""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from omegaconf import OmegaConf

from fastwam.datasets.lerobot.d3 import D3LeRobotDataset, D3VideoDataset
from fastwam.utils.temporal import validate_action_video_alignment, video_sample_indices


def test_one_second_window():
    indices = video_sample_indices(51, 6.25)
    assert indices == [0, 6, 12, 19, 25, 31, 38, 44, 50]
    assert indices[::4] == [0, 25, 50]
    assert video_sample_indices(33, 4) == list(range(0, 33, 4))
    with pytest.raises(ValueError, match="latent intervals"):
        validate_action_video_alignment(51, 9)
    with pytest.raises(ValueError, match="temporal factor"):
        video_sample_indices(51, 5)


def test_d3_camera_and_action_timestamps(tmp_path, monkeypatch):
    cfg = OmegaConf.load(Path(__file__).parents[2] / "configs/data/d3.yaml").train
    features = {"action": {"shape": [55]}, "observation.state": {"shape": [55]}}
    (tmp_path / "meta").mkdir()
    info = tmp_path / "meta/info.json"
    info.write_text(json.dumps({"fps": 50, "features": features}))
    metadata = SimpleNamespace(repo_id=str(tmp_path), total_episodes=1, fps=50)
    episode = SimpleNamespace(episode_data_index={"from": torch.tensor([0]), "to": torch.tensor([60])})
    monkeypatch.setattr(D3LeRobotDataset, "metadata_cls", lambda *args, **kw: metadata)
    monkeypatch.setattr(D3LeRobotDataset, "multi_dataset_cls",
                        lambda *args, **kw: SimpleNamespace(_datasets=[episode], **kw))
    kwargs = dict(dataset_dirs=[str(tmp_path)], shape_meta=OmegaConf.to_container(cfg.shape_meta),
                  obs_size=cfg.num_frames, action_size=cfg.num_frames - 1,
                  image_subsample_stride=cfg.action_video_freq_ratio, val_set_proportion=0)
    offsets = D3LeRobotDataset(**kwargs).multi_dataset.delta_timestamps
    assert offsets["action"] == [i / 50 for i in range(50)]
    assert offsets["observation.state"] == [i / 50 for i in range(51)]
    for camera in ("cam_head", "cam_left_wrist", "cam_right_wrist"):
        assert offsets[f"observation.images.{camera}"] == [i / 50 for i in (0, 6, 12, 19, 25, 31, 38, 44, 50)]
    info.write_text(json.dumps({"fps": 40, "features": features}))
    with pytest.raises(ValueError, match="50 Hz"):
        D3LeRobotDataset(**kwargs)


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
