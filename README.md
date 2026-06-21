# ACT Cross-Environment Generalization

本项目用于完成“基于 LeRobot 的 ACT 策略跨环境泛化挑战”。实验目标是比较：

- 仅使用 CALVIN 环境 A 训练的 ACT baseline；
- 使用 CALVIN 环境 A/B/C 混合数据训练的 ACT joint model；
- 两者在未见过的环境 D 上的 zero-shot 泛化表现。

## 1. 环境配置

建议使用 Python 3.10：

```bash
conda create -n act-crossenv python=3.10 -y
conda activate act-crossenv
pip install -r requirements.txt
```

## 2. 数据准备

本项目默认按 Hugging Face 数据集
[`xiaoma26/calvin-lerobot`](https://huggingface.co/datasets/xiaoma26/calvin-lerobot/tree/main)
准备数据。该仓库包含四个 LeRobot 格式子目录：

```text
splitA
splitB
splitC
splitD
```

项目配置中直接使用 `splitA -> Env A`、`splitB -> Env B`、`splitC -> Env C`、`splitD -> Env D`。

下载并整理到本地：

```bash
python scripts/download_calvin_data.py --config configs/data_sources.yaml
```

数据集较大，脚本默认使用符号链接，避免 Hugging Face cache 和 `data/processed` 各存一份。AutoDL 上建议先把 cache 放到数据盘：

```bash
export HF_HOME=/root/autodl-tmp/hf_cache
export HF_HUB_ENABLE_HF_TRANSFER=1
```

如果磁盘紧张，可以先只下载训练需要的 A/B/C，等评估前再下载 D：

```bash
python scripts/download_calvin_data.py --env A --env B --env C
python scripts/download_calvin_data.py --env D
```

构造 Env A/B/C 联合训练集：

```bash
python scripts/merge_env_abc.py --config configs/data_sources.yaml --force
```

这一步会把本地 `splitA/splitB/splitC` 的 LeRobot parquet 与 metadata 重新编号，生成 `data/processed/calvin_env_abc_lerobot`。

## 3. 训练

### Env A baseline

先修改 [configs/train_env_a.yaml](configs/train_env_a.yaml) 中的数据集路径或 `dataset.repo_id`，然后运行：

```bash
python scripts/train.py --config configs/train_env_a.yaml
```

### Env A/B/C joint model

先修改 [configs/train_env_abc.yaml](configs/train_env_abc.yaml)，确保使用 Env A/B/C 混合后的 LeRobot 数据集，然后运行：

```bash
python scripts/train.py --config configs/train_env_abc.yaml
```

两组训练默认使用相同 ACT 架构和超参数，仅训练数据不同。
ACT 官方文档使用 LeRobot 内置的 `policy.type=act` 选择 ACT 策略；本项目两份训练配置均显式设置了相同的 `policy.chunk_size`、`policy.n_action_steps`、backbone、层数、batch size、learning rate 和训练步数。

## 4. Zero-shot 测试

本项目采用离线 zero-shot 动作误差评估：两个策略只读取未见过的 Env D 观测，并与 Env D 数据集中的专家动作比较，不使用 Env D 进行训练或微调。

全 7 维动作误差：

```bash
python scripts/eval_env_d_action_l1.py \
  --env-d-root data/processed/calvin_env_d_lerobot \
  --repo-id local/calvin_env_d \
  --model EnvA=outputs/checkpoints/act_env_a \
  --model EnvABC=outputs/checkpoints/act_env_abc \
  --out outputs/results/env_d/action_error_summary.csv \
  --json-out outputs/results/env_d/action_error_summary.json
```

只评估机械臂 6 维动作，排除二值/离散特征更强的 gripper 维度：

```bash
python scripts/eval_env_d_action_l1.py \
  --env-d-root data/processed/calvin_env_d_lerobot \
  --repo-id local/calvin_env_d \
  --model EnvA=outputs/checkpoints/act_env_a \
  --model EnvABC=outputs/checkpoints/act_env_abc \
  --dims 0 1 2 3 4 5 \
  --l1-only \
  --out outputs/results/env_d/arm_action_l1_summary.csv \
  --json-out outputs/results/env_d/arm_action_l1_summary.json
```
