# α-MDF toy demo: attention as the Kalman gain

A small, CPU-only re-implementation of **α-MDF: An Attention-based Multimodal Differentiable Filter for Robot State Estimation**
(Xiao Liu, Yifan Zhou, Shuhei Ikemoto, Heni Ben Amor, CoRL 2023):
[paper / project page](https://alpha-mdf.github.io) · [official code](https://github.com/ir-lab/alpha-MDF).

The demo trains α-MDF on a toy 2-link arm watched by two unreliable sensors. It compares α-MDF against a fixed-gain ablation and against each sensor on its own. Training takes about 25 min on 3 CPU threads.

[中文说明](#中文说明) is below the English section.

---

## Main contributions of the paper

1. **Attention gain instead of the Kalman gain.** In a classic or differentiable Kalman filter the gain is a fixed algorithmic step that needs an explicit observation model `h(x)` and noise covariances. α-MDF replaces this update step with a learned attention module, so the gain is context-dependent:
   - Each latent dimension is a token whose features are the ensemble of samples along that dimension, so every token is a distribution.
   - Learned query tokens attend over the zero-centred ensembles of the predicted state and of every modality's latent observation.
   - A causality mask keeps only the diagonal of each block, so latent index *i* only looks at index *i* of each source.
   - The result is a per-dimension, input-dependent weighting of prediction vs. each sensor (Eq. 5).

   No explicit observation model is needed, so raw images, depth maps and other high-dimensional sensors can be used directly.
2. **Filtering in a learned latent space.** All parts of the filter are learned networks that operate in a 256-D latent space, each paired with a decoder that maps back to the actual state:
   - a stochastic transformer process model over a window of past latent states plus the action
   - one stochastic encoder per modality
   - the attention gain itself

   Losses on the prediction, the fused estimate and every encoder (L = L_f + L_e2e + L_s, Eq. 6) keep all latents decodable. This latent space lets the filter capture highly nonlinear dynamics, such as soft robots.
3. **Multimodal fusion that tolerates missing sensors.** The same attention fuses any number of modalities (RGB, depth, joints, force/torque, IMUs). A missing modality is simply masked out of the attention, with no retraining, so the model can be trained and run on any subset of sensors.
4. **Empirical results.**
   - **KITTI visual odometry:** 88 / 83 / 79% lower translational error than dEKF / DPF / dPF-M-lrn.
   - **UR5 manipulation (simulated and real):** roughly 4× lower error than the multimodal sensor-fusion baselines of Lee et al. 2020. For example, real-robot end-effector error drops from 7.35 cm to 3.04 cm.
   - **Tensegrity soft robot:** up to 45% lower error than differentiable-filter baselines.

## The toy task

| | |
|---|---|
| **State** `x_t` | `[q1, q2, ee_x, ee_y]`: joint angles of a planar 2-link arm (1 m links) and end-effector position |
| **Action** `a_t` | joint-velocity odometry with per-sequence bias and white noise. Integrating it alone drifts by over 1 m. |
| **Modality 1: camera** | 32×32 rendering of the arm with pixel noise. About 20% of the time a large random occluder hides part of the arm. |
| **Modality 2: joint encoders** | resolver-style `[sin q1, cos q1, sin q2, cos q2]`. About 19% of the time a noise burst makes the readings garbage. |

![sensors](results/sensors.png)

The two sensors fail at different, random times, so a good filter has to decide *per time step* whom to trust. That is the job α-MDF's attention gain is meant to learn.

## What is implemented ([alphamdf/model.py](alphamdf/model.py))

| Paper | Here |
|---|---|
| Eq. 7, auxiliary model *A* that lifts the true state to a latent ensemble (used to start training windows, and for test-time initialisation as in the official code) | `AuxiliaryModel` |
| Eq. 3, stochastic transformer process model with positional and type (state/action) embeddings | `ProcessModel` (2 layers, MC-dropout) |
| Eq. 4, stochastic sensor encoders `s_m` | `ImageEncoder` (CNN), `VectorEncoder` (MLP) |
| Eq. 5, attention gain: learned queries; zero-centred ensemble keys; raw values; diagonal causality mask; modality masking | `AttentionGain` |
| Decoder *D* and loss L = L_f + L_e2e + L_s (Eq. 6), modality dropout, the official repo's unrolled training curriculum | `Decoder`, [alphamdf/filtering.py](alphamdf/filtering.py) |
| *Ablation (not in the paper):* the same filter, but per-dimension weights are learned **constants**, i.e. a context-independent gain | `FixedGain` |

Sizes are scaled down for a CPU: latent `dx = 64` (paper: 256), ensemble `E = 16`, window `N = 8`.

### Where this demo deviates from the paper, and why

A direct port first **diverged** at test time, and the learned gain was constant. Fixing that took the changes below. Each one is commented in the code.

1. **Perturbed training windows plus a 6-step unroll.** If every training window starts from the ground truth, the prediction is always better than the sensors. The gain then learns to ignore observations, and the 190-step recursive rollout at test time drifts away. Training windows now start from a randomly drifted state (`perturb_window`).
2. **tanh-bounded latents.** The update is a convex combination, so the filter can never leave `[-1, 1]^dx`. This prevents open-loop blow-ups.
3. **Gaussian stochastic encoders plus sorted ensemble keys.** The attention can only adapt if the keys carry uncertainty:
   - MC-dropout spread alone was a weak signal, so the encoders output a mean and an input-dependent σ.
   - Each key token is sorted, so it becomes an empirical quantile function, and no LayerNorm is applied to it. A linear projection can then read its spread. Without this, the gain collapsed to a constant.
4. **Latent alignment loss.** The decoder alone does not pin down a unique latent per state. Different encoders could encode the same pose as different vectors, and mixing them decodes to garbage. Each encoder's latent mean is therefore pulled toward `A(x_t)`. The official repo has a similar, disabled consistency term.

## Results

`python run_demo.py`: 30 held-out test sequences of 200 steps. Mean absolute error after the 8-step initialisation window:

![mae](results/mae.png)

| Method | Joint MAE (deg) | End-effector error (cm) |
|---|---:|---:|
| camera encoder only (per frame) | 7.49 | 13.32 |
| joint encoder only (per frame) | 7.54 | 25.92 |
| dead reckoning (process model only) | 38.03 | 133.47 |
| α-MDF, camera only | 3.29 | 7.86 |
| α-MDF, joints only | 15.74 | 48.26 |
| fixed-gain filter (camera + joints) | 3.79 | 10.22 |
| **α-MDF (camera + joints)** | **2.83** | **7.20** |

End-effector error (cm), split by sensor condition:

| Condition | camera enc. | joint enc. | fixed gain | **α-MDF** |
|---|---:|---:|---:|---:|
| both sensors clean | 4.54 | 8.78 | 4.25 | 5.15 |
| camera occluded | 44.78 | 8.64 | 18.87 | **13.41** |
| joint-encoder fault | 4.10 | 94.89 | 18.44 | **5.95** |

**The gain is context-dependent.** When the camera is occluded, the average attention on the camera drops from 0.57 to 0.45 and weight moves to the prediction (0.38 → 0.48). It works because the camera encoder widens its ensemble under occlusion. The fixed gain cannot do this, and it loses most during sensor failures. During joint faults it scores 18.4 cm vs 6.0 cm for α-MDF, because it keeps blending in the broken joints.

![tracking](results/tracking.png)

The learned attention map shows the diagonal causality structure of Eq. 5. Each latent index only weighs the same index of the prediction and of each sensor, and the weights differ per dimension:

![attention map](results/attention_map.png)

### Missing modalities (and an honest limitation)

At test time the camera is removed for t = 60–110 and the joints for t = 130–180. The removed modality is simply masked in the attention.

| End-effector error in window (cm) | α-MDF | fixed gain | α-MDF, nothing removed |
|---|---:|---:|---:|
| camera removed | 34.07 | **17.45** | 8.06 |
| joints removed | **7.88** | 11.91 | 7.27 |

Removing the joints barely affects α-MDF. Removing the camera hurts it a lot: the learned gain relies almost entirely on the camera (average joint weight is only about 0.05). Without the camera, α-MDF falls back to near dead reckoning, and so does "α-MDF, joints only" (48 cm).

The cause is that the joint encoder is the weaker sensor in this toy: about 9 cm frame-wise even when clean, vs about 4.5 cm for the camera. Our training also mostly shows both modalities together. So the attention learned "camera when possible, otherwise the prediction" instead of fully exploiting the joints. This echoes the paper's own remark that more modalities do not automatically help.

![missing modality](results/missing_modality.png)

## Run it

```bash
python -m venv .venv && . .venv/bin/activate     # or: uv venv && uv pip install -r requirements.txt
pip install -r requirements.txt
python run_demo.py                 # trains both models (~25 min, 3 threads each if run in parallel), evaluates, writes results/
python run_demo.py --steps 800     # quick, lower quality
pytest -q                          # attention-gain unit tests (diagonal mask, convexity, missing modalities)
```

To train the two models in parallel: `python run_demo.py --train-only attention & python run_demo.py --train-only fixed; wait; python run_demo.py`. Checkpoints are cached in `results/checkpoints/`. Numbers move by a few tenths of a cm between runs and machines.

## Files

```
alphamdf/task.py       toy arm simulator, renderer, sensor faults
alphamdf/model.py      process model, encoders, attention gain (Eq. 5), fixed-gain ablation, decoder
alphamdf/filtering.py  training (Eq. 6 losses + curriculum) and recursive filtering
run_demo.py            train / evaluate / plot; writes results/metrics.json and figures
tests/test_model.py    unit tests
```

## Citation

```bibtex
@inproceedings{liu2023alphamdf,
  title     = {$\alpha$-MDF: An Attention-based Multimodal Differentiable Filter for Robot State Estimation},
  author    = {Liu, Xiao and Zhou, Yifan and Ikemoto, Shuhei and Ben Amor, Heni},
  booktitle = {Conference on Robot Learning (CoRL)},
  year      = {2023}
}
```

This is an independent educational re-implementation, not affiliated with the authors. For the real experiments (KITTI, UR5, tensegrity robot), use the [official code](https://github.com/ir-lab/alpha-MDF).

---

## 中文说明

这是论文 **《α-MDF：基于注意力机制的多模态可微滤波器用于机器人状态估计》**（Xiao Liu、Yifan Zhou、Shuhei Ikemoto、Heni Ben Amor，CoRL 2023）的简化复现，只需 CPU 即可运行。
[论文/项目主页](https://alpha-mdf.github.io) · [官方代码](https://github.com/ir-lab/alpha-MDF)

本 demo 在一个二连杆机械臂玩具任务上训练 α-MDF。机械臂由两个不可靠的传感器观测。我们把 α-MDF 与"固定增益"消融版本以及单个传感器的直接估计进行对比。在 3 个 CPU 线程上训练约 25 分钟。

### 论文的主要贡献

1. **用注意力取代卡尔曼增益。** 在传统卡尔曼滤波和已有的可微滤波器中，增益是固定的算法步骤，需要显式的观测模型 `h(x)` 和噪声协方差。α-MDF 用一个可学习的注意力模块取代这一更新步骤，使增益随上下文变化：
   - 每个潜在维度是一个 token，其特征是该维度上的集合（ensemble）样本，因此每个 token 本身就是一个分布。
   - 可学习的查询向量对"预测状态"和"各模态潜在观测"的零均值化集合做注意力。
   - 因果掩码只保留每个块的对角线，使第 *i* 个潜在维度只关注各来源的第 *i* 维。
   - 由此得到逐维度、随输入变化的"预测 vs. 各传感器"加权（式 5）。

   因为不需要显式观测模型，图像、深度图等高维传感器可以直接使用。
2. **在学习到的潜在空间中滤波。** 滤波器的各个部分都是在 256 维潜在空间中运行的神经网络，并配有解码器映射回真实状态：
   - 随机 Transformer 过程模型（输入过去若干步潜在状态和动作）
   - 每个模态一个随机编码器
   - 注意力增益本身

   通过对预测、融合结果和各编码器同时施加损失（L = L_f + L_e2e + L_s，式 6），保证所有潜在表示都可解码。潜在空间使滤波器能够刻画软体机器人等高度非线性的动力学。
3. **可容忍传感器缺失的多模态融合。** 同一个注意力模块可以融合任意数量的模态（RGB、深度、关节、力/力矩、IMU）。某个模态缺失时，只需在注意力中把它屏蔽掉，无需重新训练，因此训练和测试都可以使用任意的传感器子集。
4. **实验结果。**
   - **KITTI 视觉里程计：** 平移误差比 dEKF / DPF / dPF-M-lrn 分别降低 88% / 83% / 79%。
   - **UR5 操作任务（仿真和真机）：** 误差比 Lee 等人 2020 年的多模态传感器融合基线降低约 4 倍。例如，真机末端位置误差从 7.35 cm 降到 3.04 cm。
   - **张拉整体（tensegrity）软体机器人：** 误差比可微滤波基线最多降低 45%。

### 玩具任务

- **状态：** 平面二连杆机械臂（连杆长 1 m）的关节角和末端位置 `[q1, q2, ee_x, ee_y]`。
- **动作：** 带偏置和白噪声的关节速度里程计。只靠积分会漂移超过 1 m。
- **模态 1（相机）：** 32×32 渲染图像，带像素噪声。约 20% 的时间有随机大块遮挡物挡住机械臂。
- **模态 2（关节编码器）：** 旋转变压器式读数 `[sin q1, cos q1, sin q2, cos q2]`。约 19% 的时间出现噪声突发，读数失效。

两个传感器在不同的随机时刻失效，滤波器必须在每一时刻判断该相信谁。这正是 α-MDF 注意力增益要学习的能力。

### 与论文的差异及原因

直接照搬时，测试阶段的滤波器会**发散**，而且学到的增益是常数。为此做了以下修改，每一项都在代码里有注释：

1. **扰动训练窗口 + 展开 6 步。** 如果每个训练窗口都从真值出发，预测总是比传感器更准。增益于是学会忽略观测，测试时 190 步的递归滤波就会漂走。现在训练窗口从随机漂移过的状态出发（`perturb_window`）。
2. **用 tanh 约束潜在空间。** 更新是凸组合，因此滤波器永远不会离开 `[-1, 1]^dx`，避免开环发散。
3. **高斯随机编码器 + 排序后的集合作为 key。** 只有 key 携带不确定性信息，注意力才能自适应：
   - 仅靠 MC-dropout 的离散度信号太弱，因此编码器输出均值和随输入变化的 σ。
   - 每个 key token 先排序，相当于经验分位数函数，并且不再对它做 LayerNorm。这样线性投影就能读出离散度。不这样做的话，增益会退化为常数。
4. **潜在对齐损失。** 仅靠解码器并不能让每个状态对应唯一的潜在向量。不同编码器可能把同一姿态编码成不同的向量，混合后解码得到的是垃圾。因此把各编码器的潜在均值拉向 `A(x_t)`。官方代码里也有类似但被关闭的一致性项。

### 结果（30 条测试序列，每条 200 步）

| 方法 | 关节误差 (°) | 末端误差 (cm) |
|---|---:|---:|
| 仅相机编码器（逐帧） | 7.49 | 13.32 |
| 仅关节编码器（逐帧） | 7.54 | 25.92 |
| 纯航位推算（仅过程模型） | 38.03 | 133.47 |
| α-MDF，仅相机 | 3.29 | 7.86 |
| α-MDF，仅关节 | 15.74 | 48.26 |
| 固定增益滤波（相机 + 关节） | 3.79 | 10.22 |
| **α-MDF（相机 + 关节）** | **2.83** | **7.20** |

- **增益随上下文变化。** 相机被遮挡时，相机平均注意力权重从 0.57 降到 0.45，权重转移到预测上（0.38 → 0.48）。这是因为相机编码器在遮挡时会主动扩大其集合的离散度。
- **固定增益做不到这一点，在传感器失效时损失最大。** 遮挡时末端误差为 18.9 cm（α-MDF 为 13.4 cm）。关节故障时为 18.4 cm（α-MDF 为 6.0 cm），因为它仍在不断混入已损坏的关节读数。
- **局限（如实报告）：** 测试时去掉关节编码器，α-MDF 几乎不受影响（7.9 cm，固定增益为 11.9 cm）。但去掉相机后误差升到 34.1 cm，而固定增益为 17.4 cm。原因是学到的增益几乎完全依赖相机（关节权重仅约 0.05）：在这个玩具任务里，关节编码器本身就是较弱的传感器，训练中两个模态也大多同时出现。这与论文中"模态越多不一定越好"的观察一致。

### 运行

```bash
pip install -r requirements.txt
python run_demo.py              # 训练两个模型、评估、在 results/ 下生成图表和 metrics.json
python run_demo.py --steps 800  # 快速版（效果较差）
pytest -q                       # 注意力增益单元测试
```

本项目是独立的教学性复现，与原作者无关。完整实验（KITTI、UR5、张拉整体机器人）请使用[官方代码](https://github.com/ir-lab/alpha-MDF)。
