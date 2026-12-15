"""D3 absolute actions and three synced RGB views on the 50 Hz clock."""
import json
from pathlib import Path

import torch

from .base_lerobot_dataset import BaseLerobotDataset
from .robot_video_dataset import RobotVideoDataset


class D3LeRobotDataset(BaseLerobotDataset):
    presample_images = True

    def __init__(self, dataset_dirs, **kwargs):
        for root in dataset_dirs:
            info = json.loads((Path(root) / "meta/info.json").read_text())
            if info["fps"] != 50:
                raise ValueError(f"Expected 50 Hz D3 data at {root}")
            for key in ("action", "observation.state"):
                if info["features"][key]["shape"] != [55]:
                    raise ValueError(f"Expected 55 coordinates in {root}: {key}")
        super().__init__(dataset_dirs=dataset_dirs, **kwargs)

    def get_dataset_stats(self, preprocessor):
        # The native z-score normalizer consumes global statistics. Count each actual
        # training frame once, independent of episode length and end padding.
        means, m2, count = {}, {}, 0
        for episode in range(self.multi_dataset.num_episodes):
            raw = self.multi_dataset.get_episode_data(episode)
            n = len(raw["action"])
            if not n:
                raise ValueError(f"Empty D3 training episode {episode}")
            for group, key in (("state", "observation.state"), ("action", "action")):
                x = raw[key].double()
                if x.shape != (n, 55) or not x.isfinite().all():
                    raise ValueError(f"Invalid {key} in training episode {episode}")
                var, mean = torch.var_mean(x, dim=0, unbiased=False)
                delta = mean - means.get(group, mean)
                m2[group] = m2.get(group, 0) + var * n + delta.square() * count * n / (count + n)
                means[group] = mean - delta * count / (count + n)
            count += n
        return {group: {"default": {"global_mean": mean.float(),
                                    "global_std": (m2[group] / count).sqrt().float()}}
                for group, mean in means.items()}


class D3VideoDataset(RobotVideoDataset):
    base_dataset_cls = D3LeRobotDataset

    def __init__(self, dataset_dirs, training_dirs=(), **kwargs):
        roots = {Path(path).resolve() for path in dataset_dirs}
        if len(roots) != len(dataset_dirs) or roots.intersection(Path(p).resolve() for p in training_dirs):
            raise ValueError("Expected distinct directories for D3 training and held-out episodes")
        if (kwargs.get("num_frames") != 51 or kwargs.get("action_video_freq_ratio") != 6.25
                or kwargs.get("global_sample_stride", 1) != 1):
            raise ValueError("Expected 50 consecutive D3 actions and 9 video frames")
        super().__init__(dataset_dirs=dataset_dirs, **kwargs)

    def _get(self, idx):
        data = super()._get(idx)
        data["proprio_is_pad"] = data["proprio_is_pad"][:-1]
        return data
