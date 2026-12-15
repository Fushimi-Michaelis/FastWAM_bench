# D3 Fast-WAM Joint

所有 D3 任务混合训练一份权重。模型使用当前的头部、左腕、右腕 RGB、任务指令和 55 维实测状态。每次预测 50 个连续的绝对目标，控制频率 50 Hz。采用上游 Fast-WAM Joint，视频与动作一起去噪。训练取 t 到 t+49 的 50 行动作。视频监督包含当前帧和一秒后的末帧，按最近采样点选取偏移为 0、6、12、19、25、31、38、44、50 的 9 帧。视频编码后两个时间区间各对应 25 步动作。在线推理只提供当前三路图像，未来的视频表示由模型预测。

## 数据与配置

使用按原始 episode 划分的 LeRobot v2.0 或 v2.1 导出。训练与留出目录各自包含标准 meta、按回合保存的 Parquet 和三路 MP4。每行有 50 Hz 时间戳、任务索引、55 维 float32 的 `observation.state` 和 `action`。状态取当前实测值，动作取该控制区间结束时的目标。两列均按世界系底盘 x、y、yaw，底座系左掌和右掌的 xyz 与旋转向量，左右手各 20 个关节角排列。任务文字取本地 `meta/tasks.jsonl`。

图像键为 `observation.images.cam_head`、`observation.images.cam_left_wrist`、`observation.images.cam_right_wrist`。先将每路 RGB 缩放到 240×320，再拼成 384×320 的画面，头部在上，左腕与右腕在下。回合末尾补齐的动作和视频带有各自的掩码。归一化按全部训练帧计算逐维均值与标准差，部署和留出集使用该次运行的 `dataset_stats.json`。

## 在训练节点运行

在 FastWAM 仓库根目录使用上游训练环境，将共享数据、基础权重、文本缓存和训练输出放到 hdd2 项目盘。单节点 1 或 2 张 H100 80 GB，`NPROC` 设为已分配的 GPU 数。配置使用 BF16 和 ZeRO-2，将优化器状态放在 CPU 上。准备好 CUDA 工具链及 DeepSpeed CPUAdam 扩展。[上游环境与基础模型准备](../../README.md#model-preparation)

```bash
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export DIFFSYNTH_MODEL_BASE_PATH="$PROJECT_DISK/wan"
export D3_FASTWAM_TRAIN="$PROJECT_DISK/d3/train"
export D3_FASTWAM_HELD_OUT="$PROJECT_DISK/d3/held_out"
export D3_FASTWAM_CACHE="$PROJECT_DISK/d3/fastwam_text"
export OUT="$PROJECT_DISK/runs/d3_fastwam"
export BACKBONE="$PROJECT_DISK/wan/d3_action_backbone.pt"

python scripts/preprocess_action_dit_backbone.py \
  --model-config configs/model/fastwam_joint.yaml --output "$BACKBONE" \
  --device cuda --dtype bfloat16
python scripts/precompute_text_embeds.py task=d3_joint
accelerate launch --use_deepspeed --num_machines 1 --num_processes "$NPROC" \
  --deepspeed_config_file examples/d3/zero2.json scripts/train.py task=d3_joint \
  model.action_dit_pretrained_path="$BACKBONE" output_dir="$OUT"
```

上游脚本从 Wan2.2-TI2V-5B 的视频 DiT 派生匹配的动作骨干。训练时复用兼容的骨干参数，动作输入层、动作输出层及状态投影使用 D3 的 55 维布局。训练更新视频与动作专家及状态投影，VAE 和文本编码器固定。训练采用预计算的 T5 指令缓存。部署用同版本 T5 在线编码评测指令。

若任务已有各自的导出目录，在预计算和训练两条命令上指定相同的 Hydra 列表，例如 `'data.train.dataset_dirs=[/data/pick/train,/data/place/train]'` 和 `'data.val.dataset_dirs=[/data/pick/held_out,/data/place/held_out]'`。所有目录共用同一个模型和归一化统计。

## 部署

保留运行目录的 `config.yaml`、`dataset_stats.json` 和 `checkpoints/weights/step_*.pt` 相对布局。部署机需要 FastWAM 源码、相同的 Wan VAE、文本编码器和分词器，以及 benchmark 的 inference 依赖。设置 `DIFFSYNTH_MODEL_BASE_PATH`、`D3_FASTWAM_CHECKPOINT` 后，通过 benchmark 的 `d3_fastwam` 启动。服务加载已训练的视频和动作专家及状态投影，按请求顺序为每个环境返回完整的一秒动作块。
