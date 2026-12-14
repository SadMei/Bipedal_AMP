# 各训练条件的最新模型

发布日期：2026-12-14。每个训练条件仅收录现存最新保存点的 ONNX／PT；不同模型结构、物理版本和训练配置分别保留。
视频、轨迹、数据集、环境安装冒烟实验和同一条件的中间迭代不加入本次发布。旧本地实验文件保留，未重写 Git 历史。

所有 ONNX／PT 由 Git LFS 管理。首次下载执行：

```bash
git lfs install
git lfs pull
```

可用 `git lfs pull --include="checkpoints/latest/<条件名>/*"` 只下载某个新发布条件；历史文件的精确路径见下表。
完整来源、文件大小、SHA-256、输入输出约定、训练状态及验证结果见 [catalog.json](catalog.json)。

| 训练条件 | 保存迭代 | 模型 | 状态 |
| --- | ---: | --- | --- |
| `bsrl_lafan_serial_mlp_20261120` | 24000 | [ONNX](../checkpoints/latest/bsrl_lafan_serial_mlp_20261120/policy.onnx) / [训练 PT](../checkpoints/latest/bsrl_lafan_serial_mlp_20261120/model_24000.pt) | 停止于 24000 checkpoint |
| `bsrl_r2_scheme_c_initial_motor_map` | 2000 | [ONNX](../checkpoints/latest/bsrl_r2_scheme_c_initial_motor_map/policy.onnx) / [训练 PT](../checkpoints/latest/bsrl_r2_scheme_c_initial_motor_map/model_2000.pt) / [TorchScript PT](../checkpoints/latest/bsrl_r2_scheme_c_initial_motor_map/policy.pt) | 踝检查中断；旧错误电机分配，仅留作对照 |
| `bsrl_r2_scheme_c_correct_motor_map` | 2000 | [ONNX](../checkpoints/latest/bsrl_r2_scheme_c_correct_motor_map/policy.onnx) / [训练 PT](../checkpoints/latest/bsrl_r2_scheme_c_correct_motor_map/model_2000.pt) / [TorchScript PT](../checkpoints/latest/bsrl_r2_scheme_c_correct_motor_map/policy.pt) | 踝检查中断，仅留作对照 |
| `bsrl_r2_scheme_c_dr_localreset` | 29999（累计 30000 次更新） | [ONNX](../checkpoints/latest/bsrl_r2_scheme_c_dr_localreset/policy.onnx) / [训练 PT](../checkpoints/latest/bsrl_r2_scheme_c_dr_localreset/model_29999.pt) / [TorchScript PT](../checkpoints/latest/bsrl_r2_scheme_c_dr_localreset/policy.pt) | 完成 30000 轮 |
| `2026-08-21_16-32-18_formal_run1_8192` | 未知 | [ONNX](../logs/rsl_rl/bsrl_amp/2026-08-21_16-32-18_formal_run1_8192/exported/policy.onnx) | 历史仅存 ONNX，源 PT 缺失 |
| `2026-08-22_16-36-36_motor_limits_formal1_8192` | 未知 | [ONNX](../logs/rsl_rl/bsrl_amp/2026-08-22_16-36-36_motor_limits_formal1_8192/exported/policy.onnx) | 历史仅存 ONNX，源 PT 缺失 |
| `2026-08-24_00-16-13_no_actor_feet_formal1_8192` | 未知 | [ONNX](../logs/rsl_rl/bsrl_amp/2026-08-24_00-16-13_no_actor_feet_formal1_8192/exported/policy.onnx) | 历史仅存 ONNX，源 PT 缺失 |
| `2026-08-27_14-01-56_no_actor_feet_noheading_formal2_8192` | 未知 | [ONNX](../logs/rsl_rl/bsrl_amp/2026-08-27_14-01-56_no_actor_feet_noheading_formal2_8192/exported/policy.onnx) | 历史仅存 ONNX，源 PT 缺失 |
| `2026-08-28_01-43-09_no_actor_feet_noheading_estimator_criticpriv8_formal1_8192` | 未知 | [ONNX](../logs/rsl_rl/bsrl_amp/2026-08-28_01-43-09_no_actor_feet_noheading_estimator_criticpriv8_formal1_8192/exported/policy.onnx) | 历史仅存 ONNX，源 PT 缺失 |
| `2026-08-31_21-51-17_lafan1_newurdf_estimator_formal1_8192` | 未知 | [ONNX](../logs/rsl_rl/bsrl_amp/2026-08-31_21-51-17_lafan1_newurdf_estimator_formal1_8192/exported/policy.onnx) | 历史仅存 ONNX，源 PT 缺失 |
| `2026-08-31_21-52-19_lafan1_newurdf_noestimator_formal1_8192` | 未知 | [ONNX](../logs/rsl_rl/bsrl_amp/2026-08-31_21-52-19_lafan1_newurdf_noestimator_formal1_8192/exported/policy.onnx) | 历史仅存 ONNX，源 PT 缺失 |
| `2026-09-01_15-52-09_rewardpriv_estimator4d_formal1_8192` | 未知 | [ONNX](../logs/rsl_rl/bsrl_amp/2026-09-01_15-52-09_rewardpriv_estimator4d_formal1_8192/exported/policy.onnx) | 历史仅存 ONNX，源 PT 缺失 |
| `2026-09-01_15-54-13_lafan1_newurdf_estimator4d_resume7000_to30000` | 未知 | [ONNX](../logs/rsl_rl/bsrl_amp/2026-09-01_15-54-13_lafan1_newurdf_estimator4d_resume7000_to30000/exported/policy.onnx) | 历史仅存 ONNX，源 PT 缺失 |
| `2026-09-01_17-34-09_pd_hip150_knee200_ankle100_estimator4d_formal1_8192` | 未知 | [ONNX](../logs/rsl_rl/bsrl_amp/2026-09-01_17-34-09_pd_hip150_knee200_ankle100_estimator4d_formal1_8192/exported/policy.onnx) | 历史仅存 ONNX，源 PT 缺失 |
| `2026-09-02_11-10-01_pd_hip150_knee200_ankle100_noestimator_formal1_8192` | 未知 | [ONNX](../logs/rsl_rl/bsrl_amp/2026-09-02_11-10-01_pd_hip150_knee200_ankle100_noestimator_formal1_8192/exported/policy.onnx) | 历史仅存 ONNX，源 PT 缺失 |
| `2026-09-07_14-49-15_noestimator_mirror01_friction0515_formal1_8192` | 未知 | [ONNX](../logs/rsl_rl/bsrl_amp/2026-09-07_14-49-15_noestimator_mirror01_friction0515_formal1_8192/exported/policy.onnx) | 历史仅存 ONNX，源 PT 缺失 |
| `2026-09-14_17-51-40_pd_hip150_knee200_kd2_ankle100kd1_noestimator_mirror01_formal1_8192` | 29999 | [ONNX](../logs/rsl_rl/bsrl_amp/2026-09-14_17-51-40_pd_hip150_knee200_kd2_ankle100kd1_noestimator_mirror01_formal1_8192/exported/policy.onnx) | 历史仅存 ONNX，源 PT 缺失 |
| `2026-09-17_18-15-38_accad34_latent20_nomirror_smoke512` | 2 | [ONNX](../logs/rsl_rl/bsrl_amp/2026-09-17_18-15-38_accad34_latent20_nomirror_smoke512/exported_latent/model_2/policy.onnx) | 历史短测，仅留作记录 |
| `2026-09-19_02-30-51_accad34_latent_scale01_anklefixed_nomirror_noest_40000it_8192_formal_20260919` | 30200 | [ONNX](../logs/rsl_rl/bsrl_amp/2026-09-19_02-30-51_accad34_latent_scale01_anklefixed_nomirror_noest_40000it_8192_formal_20260919/exported/policy_model_30200.onnx) | 历史仅存 ONNX，源 PT 缺失 |

## 使用约定

新发布目录中的 `model_<迭代>.pt` 是训练 checkpoint，`policy.pt`（如存在）是 Actor TorchScript；二者用途不同。
`params/env.yaml`、`params/agent.yaml` 为对应运行冻结配置；绝对数据路径需按目标机器调整。每个目录的 manifest 保存来源和哈希。
原始 R2、方案 C 初始错误电机映射、修正映射、辨识随机化与局部复位版本不能混用。当前完成的方案 C 配置为 `bsrl_r2_scheme_c_dr_localreset`。
历史 ONNX 保留原路径。缺少源 PT 的条目仅能确认是该历史条件现存的导出文件，不能补造 checkpoint 或证明不存在更新的遗失产物。
早期策略的输入维数为 240/270，latent 策略为 480；必须使用各自的关节顺序、观测历史排列、归一化和物理配置。
