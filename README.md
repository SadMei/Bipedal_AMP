# 🤖 Legged Lab

最新模型（2026-12-14）：[按训练条件分别保存的 ONNX／PT 与下载说明](checkpoints/README.md)。权重使用 Git LFS；各条件只发布最新保存点，历史 G1 与 BSRL 结果分别标注。


[![IsaacSim](https://img.shields.io/badge/IsaacSim-5.1.0-silver.svg)](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/index.html)
[![Isaac Lab](https://img.shields.io/badge/IsaacLab-2.3.1-silver)](https://isaac-sim.github.io/IsaacLab/v2.3.1/index.html)
[![Python](https://img.shields.io/badge/python-3.11-blue.svg)](https://docs.python.org/3/whatsnew/3.11.html)
[![Linux platform](https://img.shields.io/badge/platform-linux--64-orange.svg)](https://releases.ubuntu.com/20.04/)
[![Windows platform](https://img.shields.io/badge/platform-windows--64-orange.svg)](https://www.microsoft.com/en-us/)
[![pre-commit](https://img.shields.io/badge/pre--commit-enabled-brightgreen?logo=pre-commit&logoColor=white)](https://pre-commit.com/)
[![License](https://img.shields.io/badge/license-MIT-yellow.svg)](https://opensource.org/license/mit)

## 📖 Overview

This repository is an extension for legged robot reinforcement learning based on Isaac Lab, which allows to develop in an isolated environment, outside of the core Isaac Lab repository. The RL algorithm is based on a [forked RSL-RL library](https://github.com/zitongbai/rsl_rl/tree/feature/amp). 

**Key Features:**

- `DeepMimic` for humanoid robots, including Unitree G1.
- `AMP` Adversarial Motion Priors (AMP) for humanoid robots, including Unitree G1. We suggest retargeting the human motion data by [GMR](https://github.com/YanjieZe/GMR).

## Demo

* Adversarial Motion Priors for Unitree G1:

https://github.com/user-attachments/assets/ed84a8a3-f349-44ac-9cfd-2baab2265a25

## 🔥 News & Updates

- 2025/12/16: Test in Isaac Lab 2.3.1 and RSL-RL 3.2.0. 
- 2025/12/05: Use git lfs to store large files, including motion data and robot models.
- 2025/11/23: Add Symmetry data augmentation in AMP training.
- 2025/11/22: New implementation of AMP. 
- 2025/11/19: Add DeepMimic for G1. 
- 2025/10/14: Update to support rsl_rl v3.1.1. Only walking in flat terrain is supported now.
- 2025/08/24: Support using more steps observations and motion data in AMP training.
- 2025/08/22: Compatible with Isaac Lab 2.2.0.
- 2025/08/21: Add support for retargeting human motion data by [GMR](https://github.com/YanjieZe/GMR).

## ⚙️ Installation

### Prerequisites

- **Isaac Lab**: Ensure you have installed Isaac Lab `v2.3.1`. Follow the [official guide](https://isaac-sim.github.io/IsaacLab/main/source/setup/installation/index.html).
- **Git LFS**: Required for downloading large model files.

### Setup Steps

1.  **Clone the Repository**
    Clone this repository *outside* your existing `IsaacLab` directory to maintain isolation.

    ```bash
    # Option 1: HTTPS
    git clone https://github.com/zitongbai/legged_lab
    
    # Option 2: SSH
    git clone git@github.com:zitongbai/legged_lab.git
    
    cd legged_lab
    ```

2.  **Install the Package**
    Use the Python interpreter associated with your Isaac Lab installation.

    ```bash
    python -m pip install -e source/legged_lab
    ```

3.  **Install RSL-RL (Forked Version)**
    We use a customized version of `rsl_rl` to support advanced features like AMP.

    ```bash
    # Clone outside of IsaacLab and legged_lab directories
    git clone -b feature/amp https://github.com/zitongbai/rsl_rl.git
    
    cd rsl_rl
    python -m pip install -e .
    ```

## 🚀 Usage

### Local LAFAN launchers

With this checkout's `.venv` already installed, `source env.sh` activates it and
uses direct network connections. `ISAACLAB_PATH` defaults to the sibling
`IsaacLab` checkout and can be overridden before sourcing.

```bash
./run_lafan.sh train bsrl --max_iterations 30000
./run_lafan.sh play bsrl --checkpoint /path/to/model_24000.pt --video --max_steps 1000
```

The launchers also accept `g1` (the default robot). Converted LAFAN files are
read from `../datasets/lafan1/amp/{bsrl_12dof,g1_29dof}`. Set `LAFAN_DATASET_ROOT`
to change the shared LAFAN root, or `LEGGED_LAB_MOTION_DIR` to select an exact
AMP motion directory containing its `manifest.json` and `.pkl` files.

### Independent BSRL R2 calibration experiment (2026-12-06)

`scripts/rsl_rl/train_r2_calibrated.sh` starts a fresh, separate experiment:

```bash
scripts/rsl_rl/train_r2_calibrated.sh --run_name r2_scheme_c_UNIQUE \
  --num_envs 1024 --max_iterations 30000 --save_interval 2000
```

The hardware map, corrected by the user on **2026-12-07**, is **Z90 for hip
pitch/roll and knee pitch; Z70 for hip yaw and the two ankle motors**. This
matches the original asset map. Calibration inertia, friction and
torque/speed/power envelopes follow each motor's assignment.
The December 6 run used the superseded assignment (hip yaw Z90, knee Z70)
and stopped after iteration 2073; its last saved checkpoint is iteration 2000.
That run's frozen configs and checkpoints are retained as historical artifacts.
After the correction and configuration validation, the user requested a fresh
30,000-update run on December 7. The new `r2_scheme_c_correctmap_lafan_30000_20261207`
run uses the original motor assignment and does not load the superseded weights.
Scheme C output-shaft `(Jout, Coulomb, viscous)` values are Z70
`(0.00846365, 0.492394, 0.01677001)` and Z90
`(0.02844967, 0.891132, 0.11444466)` in kg·m², N·m and N·m·s/rad.
No additional sqrt(2), reduction ratio or efficiency scaling is applied.

The profile reconstructs the documented R2 PD, scale 0.1, 20% default resets,
pushes, transmission randomization, latent actor and task/style blend 0.6.
**Historical frozen R2 YAML/checkpoints and ACCAD34 are absent on this server.**
Available LAFAN40 is used, without ACCAD's direction-labelled reference
selection. Remaining settings come from the checked-in AMP defaults. The
saved `provenance.json` lists these differences; this is not an exact historical
R2 reproduction or a single-variable comparison against the missing run.

Friction is a passive `-c*tanh(velocity/0.1)-b*velocity` torque after motor
saturation/response, with native joint friction disabled to avoid duplication.
The 0.1 rad/s regularization is a numerical choice, not an identified stiction
parameter. Ankles apply this loss in motor coordinates and map through the
current plant Jacobian. To retain the R2 serial skeleton, ankle inertia uses
the **constant diagonal of `J_ref.T diag(Jout) J_ref` at pitch=-0.2, roll=0**,
approximately 0.01695/0.00193 kg·m² for pitch/roll. This omits configuration
variation and off-diagonal inertia; it is not full closed-link dynamics.
From December 8, output-shaft inertia, Coulomb friction and viscous friction
each receive independent uniform **0.8–1.2 times the identified value** draws
per environment/motor at startup. Draws persist across episode resets. This
reuses the original relative armature range as an engineering uncertainty
band; it is not a measured confidence interval. The old absolute joint-friction
range is not directly transplanted into the motor torque model. Ankle motor
inertias are randomized before reference-Jacobian projection, including the
transmission ratio, without a second joint-coordinate inertia randomization.
The frozen December 6/7 runs retain their original fixed-friction behavior.

Runtime audits read back actual PhysX armatures, native friction, motor
assignment and gains. Existing AMP/Mimic runs are not modified. New outputs
are under `logs/rsl_rl/bsrl_amp_r2_calibrated/`; saved environment and agent YAML,
source snapshots, TensorBoard and runtime audit accompany the checkpoints.
The recorder `scripts/rsl_rl/record_latent.py` restores this typed calibration
profile from its saved YAML. Checkpoint writes stop before disk space falls
below 384 MiB, retaining previous checkpoints.
The new calibration profile latches finite geometric ankle failures until the
next control boundary, then terminates and resets only the affected episodes
through the normal termination manager. Both ankles of an affected environment
are quarantined for the remaining substeps. `first_ankle_fault.json` and `.pt`
capture the first invalid input (q, dq, requested torque, Jacobian, reason and
transmission parameters), before masking or reset. Numerical NaN/Inf and motor
torque/power envelope violations remain fatal. Analytic validity thresholds
are unchanged; this does not introduce explicit closed-chain dynamics.
On a fatal runtime exception, `failure_state.pt` and `failure.json` additionally
capture the exception-time state. Failed training is not automatically restarted.
Historical profiles retain their saved failure policy.

### 1. Prepare Motion Data

We have already provided some off-the-shelf motion data in the `source/legged_lab/legged_lab/data/MotionData` folder for testing. 

If you want to add more motion data, you can do so by following the steps below.

1. Retarget human motion data to the robot model. We recommend using [GMR](https://github.com/YanjieZe/GMR) for retargeting human motion data. 
2. Put the retargeted motion data in the `temp/gmr_data` folder. 
3. Use a helper script to convert the motion data to the required format:

    ```bash
    python scripts/tools/retarget/dataset_retarget.py \
        --robot g1 \
        --input_dir temp/gmr_data/ \
        --output_dir temp/lab_data/ \
        --config_file scripts/tools/retarget/config/g1_29dof.yaml \
        --loop clamp
    ```
4. Move the converted data from `temp/lab_data` to `source/legged_lab/legged_lab/data/MotionData`, and set the `MotionDataCfg` in the config file, e.g., `source/legged_lab/legged_lab/tasks/locomotion/amp/config/g1/g1_amp_env_cfg.py`. 

Please refer to the comments in the script for more details about the arguments, and refer to `scripts/tools/retarget/gmr_to_lab.py` for the data format used in this repository.

### 2. Training & Play

#### 🎭 DeepMimic

<details>
<summary>Train</summary>

To train the DeepMimic algorithm, you can run the following command:

```bash
python scripts/rsl_rl/train.py --task LeggedLab-Isaac--Deepmimic-G1-v0 --headless --max_iterations 50000
```

The `max_iterations` can be adjusted based on your needs. For more details about the arguments, run `python scripts/rsl_rl/train.py -h`.

</details>

<details>
<summary>Play</summary>

You can play the trained model in a headless mode and record the video: 

```bash
# replace the checkpoint path with the path to your trained model
python scripts/rsl_rl/play.py --task LeggedLab-Isaac-Deepmimic-G1-v0 --headless --num_envs 64 --video --checkpoint logs/rsl_rl/experiment_name/run_name/model_xxx.pt
```

</details>


#### 🏃 Adversarial Motion Priors (AMP)

<details>
<summary>Train</summary>

To train the AMP algorithm, you can run the following command:

```bash
python scripts/rsl_rl/train.py --task LeggedLab-Isaac-AMP-G1-v0 --headless --max_iterations 50000
```

If you want to train it in a non-default gpu, you can pass more arguments to the command:

```bash
# replace `x` with the gpu id you want to use
python scripts/rsl_rl/train.py --task LeggedLab-Isaac-AMP-G1-v0 --headless --max_iterations 50000 --device cuda:x agent.device=cuda:x
```

For more details about the arguments, run `python scripts/rsl_rl/train.py -h`.

</details>

<details>
<summary>Play</summary>

You can play the trained model in a headless mode and record the video: 

```bash
# replace the checkpoint path with the path to your trained model
python scripts/rsl_rl/play.py --task LeggedLab-Isaac-AMP-G1-v0 --headless --num_envs 64 --video --checkpoint logs/rsl_rl/experiment_name/run_name/model_xxx.pt
```

The video will be saved in the `logs/rsl_rl/experiment_name/run_name/videos/play` directory.

</details>

## 🗺️ Roadmap

- [ ] Add more legged robots, such as Unitree H1
- [x] Self-contact penalty in AMP
- [x] Asymmetric Actor-Critic in AMP
- [x] Symmetric Reward
- [ ] Sim2sim in mujoco
- [ ] Add support for image observations
- [ ] Walk in rough terrain with AMP

## 🙏 Acknowledgement

We would like to express our gratitude to the following open-source projects:

- [**Isaac Lab**](https://github.com/isaac-sim/IsaacLab) - The foundation of this project.
- [**RSL-RL**](https://github.com/leggedrobotics/rsl_rl) - Reinforcement learning algorithms for legged robots.
- [**AMP_for_hardware**](https://github.com/Alescontrela/AMP_for_hardware) - Inspiration for AMP implementation.
- [**GMR**](https://github.com/YanjieZe/GMR) - Excellent motion retargeting library.
- [**MimicKit**](https://github.com/xbpeng/MimicKit) - Reference for imitation learning.
