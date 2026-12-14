"""Opt-in R2 actuator calibration. Historical assets remain unchanged.

Friction acts AFTER motor saturation/response, never inside the motor command.
PhysX's native joint friction is zero to avoid double counting. Analytical
ankles retain R2's 12-DOF skeleton: motor-side friction uses the current true
Jacobian, while rotor inertia uses an explicit reference-diagonal approximation.
PhysX armature cannot represent a full, pose-dependent coupled inertia matrix.
"""
from __future__ import annotations

import torch
from isaaclab.utils import configclass
from legged_lab.assets.delayed_implicit_actuator import (
    DelayedPowerLimitedPDActuator, DelayedPowerLimitedPDActuatorCfg)
from legged_lab.assets.bsrl_reduced_ankle import (
    ReducedAnkleActuator, ReducedAnkleActuatorCfg, with_reduced_ankles)
from legged_lab.assets.bsrl_closed_ankle_geometry import CADAnkleGeometry
from legged_lab.assets.bsrl_ankle_transmission import matvec2
from legged_lab.assets.bsrl_motor_calibration import (
    Z70, Z90, R2_PD, ANKLE_REFERENCE, FRICTION_VELOCITY,
    friction_torque, reflected_inertia)


class CalibratedMotorActuator(DelayedPowerLimitedPDActuator):
    def __init__(self, cfg, *args, **kwargs):
        super().__init__(cfg, *args, **kwargs)
        self.motor_effort = torch.zeros_like(self.applied_effort)
        self.passive_effort = torch.zeros_like(self.applied_effort)
        self.coulomb_Nm = torch.full_like(self.applied_effort, cfg.coulomb_Nm)
        self.viscous_Nms = torch.full_like(self.applied_effort, cfg.viscous_Nms)
        self.motor_inertia = torch.full_like(self.applied_effort, cfg.armature)

    def compute(self, control_action, joint_pos, joint_vel):
        result = super().compute(control_action, joint_pos, joint_vel)
        self.motor_effort.copy_(self.applied_effort)
        self.passive_effort.copy_(friction_torque(
            joint_vel, self.coulomb_Nm, self.viscous_Nms,
            self.cfg.friction_velocity))
        self.applied_effort = self.motor_effort + self.passive_effort
        result.joint_efforts = self.applied_effort
        return result


@configclass
class CalibratedMotorActuatorCfg(DelayedPowerLimitedPDActuatorCfg):
    class_type: type = CalibratedMotorActuator
    coulomb_Nm: float = 0.
    viscous_Nms: float = 0.
    friction_velocity: float = FRICTION_VELOCITY


class CalibratedAnkleActuator(ReducedAnkleActuator):
    def __init__(self, cfg, *args, **kwargs):
        super().__init__(cfg, *args, **kwargs)
        self.motor_friction = torch.zeros_like(self.transmission.motor_torque)
        self.joint_friction = torch.zeros_like(self.transmission.joint_torque)
        self.coulomb_Nm = torch.full_like(self.motor_friction, cfg.motor_coulomb_Nm)
        self.viscous_Nms = torch.full_like(self.motor_friction, cfg.motor_viscous_Nms)
        self.motor_inertia = torch.full_like(self.motor_friction, cfg.motor_inertia)

    def compute(self, control_action, joint_pos, joint_vel):
        result = super().compute(control_action, joint_pos, joint_vel)
        tr = self.transmission
        q = joint_pos[:, self.q_ids]
        jac = tr.geometry.jacobian(q) * tr.ratio.unsqueeze(-1)
        active = tr.valid
        if tr.fault_tracker is not None:
            active = active & ~tr.fault_tracker.pending.any(-1, keepdim=True)
        jac = torch.where(active[..., None, None], jac, 0.)
        self.motor_friction.copy_(friction_torque(
            tr.motor_velocity, self.coulomb_Nm, self.viscous_Nms,
            self.cfg.friction_velocity))
        self.joint_friction.copy_(matvec2(jac.transpose(-1, -2), self.motor_friction))
        tr.joint_torque.add_(self.joint_friction)
        self.applied_effort[:, self.q_ids] = tr.joint_torque
        result.joint_efforts = self.applied_effort
        return result


@configclass
class CalibratedAnkleActuatorCfg(ReducedAnkleActuatorCfg):
    class_type: type = CalibratedAnkleActuator
    motor_inertia: float = Z70.inertia
    motor_coulomb_Nm: float = Z70.coulomb
    motor_viscous_Nms: float = Z70.viscous
    friction_velocity: float = FRICTION_VELOCITY
    inertia_model: str = "reference_diagonal"
    inertia_reference: tuple = ANKLE_REFERENCE


def with_calibrated_r2_motors(serial_cfg):
    cfg = with_reduced_ankles(serial_cfg)
    actuators = {}
    for group, axes, motor in (("large_motors", ("hip_pitch", "hip_roll", "knee_pitch"), Z90),
                               ("small_motors", ("hip_yaw",), Z70)):
        actuators[group] = CalibratedMotorActuatorCfg(
            joint_names_expr=[f"joint_.*_{axis}" for axis in axes],
            stiffness={f"joint_.*_{axis}": R2_PD[axis][0] for axis in axes},
            damping={f"joint_.*_{axis}": R2_PD[axis][1] for axis in axes},
            armature=motor.inertia, friction=0., dynamic_friction=0., viscous_friction=0.,
            coulomb_Nm=motor.coulomb, viscous_Nms=motor.viscous,
            effort_limit=motor.peak_torque, effort_limit_sim=1e9,
            velocity_limit=motor.peak_speed, velocity_limit_sim=1000.,
            peak_power=motor.peak_power, min_delay=0, max_delay=4)
    geometry = CADAnkleGeometry(dtype=torch.float64)
    q = torch.tensor([ANKLE_REFERENCE, ANKLE_REFERENCE], dtype=torch.float64)
    diagonal = reflected_inertia(geometry.jacobian(q)).diagonal(dim1=-2, dim2=-1)
    armature = {f"joint_{side}_ankle_{axis}": diagonal[i, j].item()
                for i, side in enumerate(("left", "right"))
                for j, axis in enumerate(("pitch", "roll"))}
    actuators["parallel_ankles"] = CalibratedAnkleActuatorCfg(
        joint_names_expr=["joint_.*_ankle_(pitch|roll)"],
        stiffness={"joint_.*_ankle_pitch": 120., "joint_.*_ankle_roll": 40.},
        damping=0., armature=armature,
        friction=0., dynamic_friction=0., viscous_friction=0.,
        effort_limit=1e9, effort_limit_sim=1e9, velocity_limit=1000., velocity_limit_sim=1000.,
        min_delay=0, max_delay=4, physics_dt=.005, failure_policy="reset_env")
    cfg.actuators = actuators
    return cfg


def randomize_calibrated_transmission(env, env_ids, ratio_range=(.97, 1.03),
                                     strength_range=(.9, 1.), response_time_range=(0., .005)):
    """R2 plant draws. Armature mapping is applied by the later joint_params event."""
    env.scene["robot"].actuators["parallel_ankles"].transmission.randomize(
        env_ids, ratio_range, strength_range, response_time_range)


def randomize_calibrated_armature(env, env_ids, asset_cfg,
                                 armature_distribution_params=(.8, 1.2),
                                 operation="scale", distribution="uniform"):
    """Existing armature DR, followed by transmission-aware reference mapping."""
    if operation != "scale" or distribution != "uniform":
        raise ValueError("Calibrated R2 armature uses startup uniform multiplicative DR")
    low, high = armature_distribution_params
    if not 0 < low <= high:
        raise ValueError("Invalid armature scale range")
    robot = env.scene[asset_cfg.name]
    rows = slice(None) if env_ids is None else env_ids
    nominal = robot.data.default_joint_armature[rows][:, asset_cfg.joint_ids]
    randomized = nominal * torch.empty_like(nominal).uniform_(low, high)
    robot.write_joint_armature_to_sim(randomized, joint_ids=asset_cfg.joint_ids, env_ids=env_ids)
    actuator = robot.actuators["parallel_ankles"]
    tr = actuator.transmission
    q = torch.tensor(actuator.cfg.inertia_reference, device=robot.device, dtype=tr.ratio.dtype).expand(
        tr.ratio[rows].shape)
    jac = tr.geometry.jacobian(q)
    actual = reflected_inertia(jac * tr.ratio[rows].unsqueeze(-1),
                              actuator.cfg.motor_inertia).diagonal(dim1=-2, dim2=-1)
    ids = [[robot.joint_names.index(f"joint_{side}_ankle_{axis}")
            for axis in ("pitch", "roll")] for side in ("left", "right")]
    current = robot.data.joint_armature[rows][:, ids]
    # Divide by the exact nominal written by the factory, not a float32/TF32
    # recomputation of the original float64 reference geometry.
    nominal = robot.data.default_joint_armature[rows][:, ids]
    # Called once at startup after joint_params (0.8..1.2 scale). No repeated
    # episode updates, and no unmeasured mass/inertia added to the CAD links.
    mapped = current * actual / nominal
    robot.write_joint_armature_to_sim(mapped.flatten(1), joint_ids=sum(ids, []), env_ids=env_ids)


def randomize_calibrated_parameters(env, env_ids, asset_cfg,
                                   armature_distribution_params=(.8, 1.2),
                                   coulomb_distribution_params=(.8, 1.2),
                                   viscous_distribution_params=(.8, 1.2),
                                   operation="scale", distribution="uniform"):
    """Identified output-shaft J/c/b times independent bounded startup draws.

    Preserve the legacy event above for frozen old runs. Ankle inertia is drawn
    in motor coordinates BEFORE reference-Jacobian reflection, not twice in
    joint coordinates. Episode resets preserve these plant parameters.
    """
    if operation != "scale" or distribution != "uniform":
        raise ValueError("Calibrated parameters require uniform multiplicative DR")
    bounds = (armature_distribution_params, coulomb_distribution_params, viscous_distribution_params)
    for low, high in bounds:
        if not 0 < low <= high:
            raise ValueError("Invalid calibrated parameter scale range")
    robot = env.scene[asset_cfg.name]
    rows = slice(None) if env_ids is None else env_ids
    for group, ac in robot.actuators.items():
        ankle = group == "parallel_ankles"
        nominal = ((ac.cfg.motor_inertia, ac.cfg.motor_coulomb_Nm, ac.cfg.motor_viscous_Nms)
                   if ankle else (ac.cfg.armature, ac.cfg.coulomb_Nm, ac.cfg.viscous_Nms))
        for values, center, interval in zip((ac.motor_inertia, ac.coulomb_Nm, ac.viscous_Nms), nominal, bounds):
            if center < 0:
                raise ValueError("Negative identified motor parameter")
            values[rows] = center * torch.empty_like(values[rows]).uniform_(*interval)
        if ankle:
            tr = ac.transmission
            q = torch.tensor(ac.cfg.inertia_reference, device=robot.device, dtype=tr.ratio.dtype).expand_as(
                tr.ratio[rows])
            jac = tr.geometry.jacobian(q) * tr.ratio[rows].unsqueeze(-1)
            armature = reflected_inertia(jac, ac.motor_inertia[rows]).diagonal(dim1=-2, dim2=-1).flatten(1)
            names = [f"joint_{side}_ankle_{axis}" for side in ("left", "right") for axis in ("pitch", "roll")]
        else:
            armature = ac.motor_inertia[rows]
            names = ac.joint_names
        ids = [robot.joint_names.index(name) for name in names]
        robot.write_joint_armature_to_sim(armature, joint_ids=ids, env_ids=env_ids)
