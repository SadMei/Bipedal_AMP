"""Reconstruct documented R2 settings and apply Scheme C in a separate run.

The historical R2 frozen YAML/weights/ACCAD34 are unavailable on this machine.
This explicitly recorded reconstruction uses the installed LAFAN references;
it does NOT claim to reproduce ACCAD's command-conditioned reference selection.
"""
from __future__ import annotations

import hashlib
from pathlib import Path


def configure(cfg, agent):
    from isaaclab.managers import EventTermCfg, ObservationTermCfg, RewardTermCfg, TerminationTermCfg
    from legged_lab.assets.bsrl import BSRL_CFG
    from legged_lab.assets.bsrl_calibrated_actuator import (
        with_calibrated_r2_motors, randomize_calibrated_transmission, randomize_calibrated_parameters)
    from legged_lab.assets.bsrl_ankle_faults import terminate_invalid_ankle
    from legged_lab.assets.bsrl_motor_calibration import calibration_metadata
    from legged_lab.latent.bsrl_config import enable_bsrl_latent
    from legged_lab.tasks.locomotion.amp.mdp.events import reset_from_ref_with_default_mixture
    from legged_lab.tasks.locomotion.amp.mdp.heading_frame import (
        HeadingReferenceVelocityCommand, heading_frame_error, heading_frame_lin_vel_xy,
        heading_frame_lin_vel_xy_exp)
    from bsrl_robustness_ablation import (
        DEFAULT_START_PROBABILITY, PUSH_INTERVAL_S, PUSH_VELOCITY_RANGE,
        TASK_STYLE_LERP, TRANSMISSION_RANGES)

    cfg.scene.robot = with_calibrated_r2_motors(BSRL_CFG).replace(prim_path="{ENV_REGEX_NS}/Robot")
    cfg.sim.dt, cfg.decimation = .005, 4
    cfg.actions.joint_pos.scale = {key: .1 for key in cfg.actions.joint_pos.scale}
    cfg.commands.base_velocity.class_type = HeadingReferenceVelocityCommand
    cfg.commands.base_velocity.ranges.lin_vel_x = (-1., 1.)
    cfg.curriculum.velocity_range_and_tracking_std.params["lin_vel_x_ranges"] = ((-1., 1.),) * 3
    cfg.rewards.heading_frame_lin_vel_xy_exp = RewardTermCfg(
        func=heading_frame_lin_vel_xy_exp, weight=1., params={"command_name": "base_velocity", "std": .4})
    cfg.observations.critic.heading_frame_error = ObservationTermCfg(
        func=heading_frame_error, params={"command_name": "base_velocity"})
    cfg.observations.critic.heading_frame_lin_vel_xy = ObservationTermCfg(
        func=heading_frame_lin_vel_xy, params={"command_name": "base_velocity"})
    cfg.events.reset_from_ref.func = reset_from_ref_with_default_mixture
    cfg.events.reset_from_ref.params["default_start_probability"] = DEFAULT_START_PROBABILITY
    cfg.events.push_robot.interval_range_s = PUSH_INTERVAL_S
    cfg.events.push_robot.params["velocity_range"] = dict(PUSH_VELOCITY_RANGE)
    # Keep R2's armature scale DR around the new nominal values. Do not replace
    # measured friction with the old absolute 0..0.05 draw or count it twice.
    cfg.events.joint_friction = None
    cfg.events.joint_params.func = randomize_calibrated_parameters
    cfg.events.joint_params.params.update(coulomb_distribution_params=(.8, 1.2),
                                         viscous_distribution_params=(.8, 1.2))
    cfg.terminations.ankle_transmission_invalid = TerminationTermCfg(func=terminate_invalid_ankle)
    cfg.events.ankle_transmission = EventTermCfg(
        func=randomize_calibrated_transmission, mode="startup", params=dict(TRANSMISSION_RANGES))
    agent.algorithm.symmetry_cfg = None
    enable_bsrl_latent(cfg, agent)
    agent.algorithm.amp_cfg.amp_discriminator.task_style_lerp = TASK_STYLE_LERP
    agent.experiment_name = "bsrl_amp_r2_calibrated"
    agent.save_interval = 2000
    agent.resume = False
    data = Path(cfg.motion_data.motion_dataset.motion_data_dir)
    manifest = data / "manifest.json"
    return {
        "calibration": calibration_metadata(),
        "baseline": "2026-09-28 R2 reconstructed from checked-in ablation code",
        "historical_frozen_config_available": False,
        "historical_weights_resumed": False,
        "fresh_training": True,
        "dataset": str(data.resolve()),
        "dataset_manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
        "motion_count": len(cfg.motion_data.motion_dataset.motion_data_weights),
        "known_baseline_differences": [
            "LAFAN40 replaces unavailable ACCAD34; no ACCAD label-conditioned clip selection",
            "Remaining rewards/DR/PPO use current checked-in defaults; exact old YAML unavailable",
            "Scheme C motor inertia, Coulomb and viscous friction each randomized by 0.8..1.2",
            "First invalid ankle input captured; finite geometry faults terminate only affected episodes",
            "Ankle motor inertia linearized at (-0.2,0), diagonal only; full current-J friction",
            "1024 environments by default for this server; checkpoints every 2000 updates"],
        "preserved_r2_contract": {
            "hardware_map": calibration_metadata()["hardware_map"],
            "action_scale": .1, "physics_dt": .005, "control_dt": .02,
            "default_reset_probability": DEFAULT_START_PROBABILITY,
            "push_interval_s": PUSH_INTERVAL_S, "push_velocity_range": PUSH_VELOCITY_RANGE,
            "transmission_ranges": TRANSMISSION_RANGES,
            "task_style_lerp": TASK_STYLE_LERP, "latent_history": 10,
            "mirror": False, "supervised_estimator": False},
    }


def runtime_audit(env, agent):
    import torch
    from legged_lab.latent.bsrl_config import runtime_audit as latent_audit
    from legged_lab.assets.bsrl_motor_calibration import motor_for_joint, R2_PD, Z70, reflected_inertia

    result = latent_audit(env, agent)
    robot = env.scene["robot"]
    rows = []
    for group, actuator in robot.actuators.items():
        nominal_motor = Z70 if group in ("small_motors", "parallel_ankles") else motor_for_joint("joint_left_hip_pitch")
        for value, nominal in ((actuator.motor_inertia, nominal_motor.inertia),
                               (actuator.coulomb_Nm, nominal_motor.coulomb),
                               (actuator.viscous_Nms, nominal_motor.viscous)):
            assert torch.all((value >= .8 * nominal - 1e-7) & (value <= 1.2 * nominal + 1e-7))
        for local, name in enumerate(actuator.joint_names):
            jid = robot.joint_names.index(name)
            axis = name.removeprefix("joint_left_").removeprefix("joint_right_")
            motor = motor_for_joint(name)
            # Gains are deliberately randomized by the pre-existing R2 PD event.
            for value, nominal in ((actuator.stiffness[:, local], R2_PD[axis][0]),
                                   (actuator.damping[:, local], R2_PD[axis][1])):
                assert torch.all(value >= nominal * .8 - 1e-4)
                assert torch.all(value <= nominal * 1.2 + 1e-4)
            if group != "parallel_ankles":
                assert actuator.cfg.coulomb_Nm == motor.coulomb
                assert actuator.cfg.viscous_Nms == motor.viscous
                assert actuator.cfg.effort_limit == motor.peak_torque
                assert actuator.cfg.velocity_limit == motor.peak_speed
                assert torch.all(robot.data.joint_armature[:, jid] >= motor.inertia * .8 - 1e-7)
                assert torch.all(robot.data.joint_armature[:, jid] <= motor.inertia * 1.2 + 1e-7)
            rows.append({"joint": name, "motor": motor.model, "PD_nominal": R2_PD[axis],
                         "armature_min": robot.data.joint_armature[:, jid].min().item(),
                         "armature_max": robot.data.joint_armature[:, jid].max().item()})
    ankle = robot.actuators["parallel_ankles"]
    tr = ankle.transmission
    q = torch.tensor(ankle.cfg.inertia_reference, device=robot.device).expand_as(tr.ratio)
    jac = tr.geometry.jacobian(q) * tr.ratio.unsqueeze(-1)
    full = reflected_inertia(jac, ankle.motor_inertia)
    expected = full.diagonal(dim1=-2, dim2=-1)
    ids = [[robot.joint_names.index(f"joint_{side}_ankle_{axis}") for axis in ("pitch", "roll")]
           for side in ("left", "right")]
    torch.testing.assert_close(robot.data.joint_armature[:, ids], expected)
    assert ankle.transmission.fault_tracker is not None
    assert "ankle_transmission_invalid" in env.termination_manager.active_terms
    startup = env.event_manager.active_terms["startup"]
    assert startup.index("ankle_transmission") < startup.index("joint_params")
    native = robot.root_physx_view.get_dof_armatures().to(robot.device)
    torch.testing.assert_close(native, robot.data.joint_armature)
    friction = robot.root_physx_view.get_dof_friction_properties()
    assert torch.count_nonzero(friction) == 0, "Duplicate native friction present"
    assert "joint_friction" not in env.event_manager.active_terms.get("startup", [])
    draws = {name: {key: [getattr(ac, key).min().item(), getattr(ac, key).max().item()]
                    for key in ("motor_inertia", "coulomb_Nm", "viscous_Nms")}
             for name, ac in robot.actuators.items()}
    result.update(joints=rows, native_armature_verified=True, native_friction_zero=True,
                  identified_parameter_ranges=draws, ankle_failure_policy="reset_env",
                  full_reference_ankle_inertia_env0=full[0].tolist(),
                  ankle_inertia_model="reference_diagonal", transmission_ratio_range=[
                      tr.ratio.min().item(), tr.ratio.max().item()])
    return result
