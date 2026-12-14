"""Independent mechanics checks; no Isaac/Kit startup required."""
import ast
import importlib.util
from pathlib import Path
import sys
import torch

from test_bsrl_closed_ankle_actuator import geometry, action
from test_bsrl_ankle_transmission import controller

ASSETS = Path(__file__).resolve().parents[1] / "legged_lab/assets"
spec = importlib.util.spec_from_file_location("bsrl_calibration_test_helpers", ASSETS / "bsrl_motor_calibration.py")
cal = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = cal
spec.loader.exec_module(cal)


def test_user_confirmed_hardware_and_units():
    for side in ("left", "right"):
        for axis in ("hip_pitch", "hip_roll", "knee_pitch"):
            assert cal.motor_for_joint(f"joint_{side}_{axis}") == cal.Z90
        for axis in ("hip_yaw", "ankle_pitch", "ankle_roll"):
            assert cal.motor_for_joint(f"joint_{side}_{axis}") == cal.Z70
    assert cal.Z90.inertia == .02844967
    assert cal.Z70.inertia == .00846365
    assert cal.Z90.peak_torque == 216.  # q1000=30.547 is not the peak rating


def test_friction_passivity_symmetry_and_high_speed_limit():
    v = torch.linspace(-30, 30, 1001, dtype=torch.float64)
    for motor in (cal.Z70, cal.Z90):
        loss = cal.friction_torque(v, motor.coulomb, motor.viscous)
        assert (loss * v).max() <= 1e-12
        torch.testing.assert_close(loss, -cal.friction_torque(-v, motor.coulomb, motor.viscous))
        at_ten = cal.friction_torque(torch.tensor(10.), motor.coulomb, motor.viscous)
        torch.testing.assert_close(at_ten, torch.tensor(-motor.coulomb - 10 * motor.viscous))


def test_reflected_inertia_energy_and_not_equal_pitch_roll():
    geo = geometry.CADAnkleGeometry(dtype=torch.float64)
    q = torch.tensor([[[-.2, 0.], [-.2, 0.]]], dtype=torch.float64)
    jac = geo.jacobian(q)
    matrix = cal.reflected_inertia(jac)
    velocity = torch.tensor([[[.6, -.3], [-.4, .7]]], dtype=torch.float64)
    motor_rate = (jac @ velocity.unsqueeze(-1)).squeeze(-1)
    energy = .5 * torch.einsum("...i,...ij,...j->...", velocity, matrix, velocity)
    torch.testing.assert_close(energy, .5 * cal.Z70.inertia * motor_rate.square().sum(-1))
    assert torch.linalg.eigvalsh(matrix).min() > 0
    assert .0169 < matrix[0, 0, 0, 0] < .0171
    assert .0019 < matrix[0, 0, 1, 1] < .0020


def test_transmission_ratio_changes_inertia_quadratically():
    geo = geometry.CADAnkleGeometry(dtype=torch.float64)
    jac = geo.jacobian(torch.zeros(4, 2, 2, dtype=torch.float64))
    torch.testing.assert_close(cal.reflected_inertia(jac * 1.03),
                               cal.reflected_inertia(jac) * 1.03**2)
    unequal = torch.tensor([.008, .009], dtype=torch.float64)
    expected = jac.transpose(-1, -2) @ torch.diag(unequal) @ jac
    torch.testing.assert_close(cal.reflected_inertia(jac, unequal), expected)


def test_ankle_friction_mapping_preserves_virtual_power():
    geo = geometry.CADAnkleGeometry(dtype=torch.float64)
    q = (torch.rand(300, 2, 2, dtype=torch.float64) - .5) * .6
    dq = torch.randn_like(q)
    ratio = torch.rand_like(q) * .06 + .97
    jac = geo.jacobian(q) * ratio.unsqueeze(-1)
    mv = (jac @ dq.unsqueeze(-1)).squeeze(-1)
    mf = cal.friction_torque(mv, cal.Z70.coulomb, cal.Z70.viscous)
    jf = (jac.transpose(-1, -2) @ mf.unsqueeze(-1)).squeeze(-1)
    torch.testing.assert_close((jf * dq).sum(-1), (mf * mv).sum(-1))
    assert (jf * dq).sum(-1).max() <= 1e-10


def test_production_ankle_adds_loss_after_motor_limits():
    base = controller()
    node = next(n for n in ast.parse((ASSETS / "bsrl_calibrated_actuator.py").read_text()).body
                if isinstance(n, ast.ClassDef) and n.name == "CalibratedAnkleActuator")
    ns = {"torch": torch, "ReducedAnkleActuator": type(base), "friction_torque": cal.friction_torque,
          "matvec2": lambda m, v: (m * v.unsqueeze(-2)).sum(-1)}
    exec(compile(ast.Module(body=[node], type_ignores=[]), "calibrated", "exec"), ns)
    cfg = base.cfg if hasattr(base, "cfg") else __import__('types').SimpleNamespace()
    cfg.physics_dt, cfg.motor_effort, cfg.motor_speed, cfg.motor_power = .005, 112., 26.18, 1250.
    cfg.motor_coulomb_Nm, cfg.motor_viscous_Nms = cal.Z70.coulomb, cal.Z70.viscous
    cfg.friction_velocity = .1
    cfg.motor_inertia = cal.Z70.inertia
    ac = ns["CalibratedAnkleActuator"](cfg, base.joint_names)
    ac.cfg = cfg
    q = torch.zeros(2, 4)
    dq = torch.tensor([[1., -2., 3., -1.], [-1., 2., -3., 1.]])
    result = ac.compute(action(q + 100.), q, dq)
    tr = ac.transmission
    jac = tr.geometry.jacobian(q[:, ac.q_ids])
    expected_motor = tr.motor_torque + ac.motor_friction
    expected_joint = (jac.transpose(-1, -2) @ expected_motor.unsqueeze(-1)).squeeze(-1)
    torch.testing.assert_close(result.joint_efforts[:, ac.q_ids], expected_joint)
    assert tr.motor_torque.abs().max() <= 112.
    assert (ac.motor_friction * tr.motor_velocity).max() <= 0.


def test_startup_armature_respects_joint_order_ratio_and_partial_update():
    from types import SimpleNamespace
    names = [f"joint_{s}_{a}" for a in ("hip_pitch", "hip_roll", "hip_yaw", "knee_pitch",
                                       "ankle_pitch", "ankle_roll") for s in ("right", "left")]
    geo = geometry.CADAnkleGeometry(dtype=torch.float64)
    q = torch.tensor([[-.2, 0.], [-.2, 0.]], dtype=torch.float64)
    diag = cal.reflected_inertia(geo.jacobian(q)).diagonal(dim1=-2, dim2=-1)
    default = torch.zeros(5, 12, dtype=torch.float64)
    for i, name in enumerate(names):
        default[:, i] = (diag[0 if "left" in name else 1, 0 if "pitch" in name else 1]
                         if "ankle" in name else cal.motor_for_joint(name).inertia)
    data = SimpleNamespace(default_joint_armature=default, joint_armature=default.clone())
    tr = SimpleNamespace(geometry=geo, ratio=torch.full((5, 2, 2), 1.03, dtype=torch.float64))
    ac = SimpleNamespace(transmission=tr, cfg=SimpleNamespace(inertia_reference=(-.2, 0.), motor_inertia=cal.Z70.inertia))
    def write(values, joint_ids, env_ids):
        data.joint_armature[env_ids[:, None], joint_ids] = values
    robot = SimpleNamespace(joint_names=names, data=data, device="cpu", actuators={"parallel_ankles": ac},
                            write_joint_armature_to_sim=write)
    node = next(n for n in ast.parse((ASSETS / "bsrl_calibrated_actuator.py").read_text()).body
                if isinstance(n, ast.FunctionDef) and n.name == "randomize_calibrated_armature")
    ns = {"torch": torch, "reflected_inertia": cal.reflected_inertia}
    exec(compile(ast.Module(body=[node], type_ignores=[]), "calibration_randomization", "exec"), ns)
    env = SimpleNamespace(scene={"robot": robot})
    selected = torch.tensor([1, 3])
    ns[node.name](env, selected, SimpleNamespace(name="robot", joint_ids=list(reversed(range(12)))),
                  armature_distribution_params=(1.1, 1.1))
    expected = default[selected] * 1.1
    for i, name in enumerate(names):
        if "ankle" in name:
            expected[:, i] *= 1.03**2
    torch.testing.assert_close(data.joint_armature[selected], expected)
    torch.testing.assert_close(data.joint_armature[[0, 2, 4]], default[[0, 2, 4]])


def test_calibrated_draws_are_motor_side_absolute_and_preserve_other_environments():
    from types import SimpleNamespace
    names = [f"joint_{s}_{a}" for a in ("hip_pitch", "hip_roll", "hip_yaw", "knee_pitch",
                                       "ankle_pitch", "ankle_roll") for s in ("right", "left")]
    actuators = {}
    for group, axes, motor in (("large_motors", ("hip_pitch", "hip_roll", "knee_pitch"), cal.Z90),
                               ("small_motors", ("hip_yaw",), cal.Z70),
                               ("parallel_ankles", ("ankle_pitch", "ankle_roll"), cal.Z70)):
        joint_names = [n for n in names if n.endswith(axes)]
        shape = (5, 2, 2) if group == "parallel_ankles" else (5, len(joint_names))
        ac = SimpleNamespace(joint_names=joint_names,
            cfg=SimpleNamespace(armature=motor.inertia, coulomb_Nm=motor.coulomb, viscous_Nms=motor.viscous,
                                motor_inertia=motor.inertia, motor_coulomb_Nm=motor.coulomb,
                                motor_viscous_Nms=motor.viscous, inertia_reference=(-.2, 0.)),
            motor_inertia=torch.full(shape, motor.inertia, dtype=torch.float64),
            coulomb_Nm=torch.full(shape, motor.coulomb, dtype=torch.float64),
            viscous_Nms=torch.full(shape, motor.viscous, dtype=torch.float64))
        if group == "parallel_ankles":
            ac.transmission = SimpleNamespace(geometry=geometry.CADAnkleGeometry(dtype=torch.float64),
                                               ratio=torch.full(shape, 1.03, dtype=torch.float64))
        actuators[group] = ac
    native = torch.zeros(5, 12, dtype=torch.float64)
    def write(values, joint_ids, env_ids):
        native[env_ids[:, None], joint_ids] = values
    robot = SimpleNamespace(joint_names=names, device="cpu", actuators=actuators,
                            write_joint_armature_to_sim=write)
    node = next(n for n in ast.parse((ASSETS / "bsrl_calibrated_actuator.py").read_text()).body
                if isinstance(n, ast.FunctionDef) and n.name == "randomize_calibrated_parameters")
    ns = {"torch": torch, "reflected_inertia": cal.reflected_inertia}
    exec(compile(ast.Module(body=[node], type_ignores=[]), "calibrated_draws", "exec"), ns)
    for _ in range(2):
        ns[node.name](SimpleNamespace(scene={"robot": robot}), torch.tensor([1, 3]),
                      SimpleNamespace(name="robot"), armature_distribution_params=(1.1, 1.1),
                      coulomb_distribution_params=(.9, .9), viscous_distribution_params=(1.2, 1.2))
    for group, ac in actuators.items():
        motor = cal.Z90 if group == "large_motors" else cal.Z70
        for key, center, scale in (("motor_inertia", motor.inertia, 1.1),
                                   ("coulomb_Nm", motor.coulomb, .9),
                                   ("viscous_Nms", motor.viscous, 1.2)):
            value = getattr(ac, key)
            torch.testing.assert_close(value[[1, 3]], torch.full_like(value[[1, 3]], center * scale))
            torch.testing.assert_close(value[[0, 2, 4]], torch.full_like(value[[0, 2, 4]], center))
    ac = actuators["parallel_ankles"]
    jac = ac.transmission.geometry.jacobian(torch.tensor([[[-.2, 0.], [-.2, 0.]]], dtype=torch.float64)) * 1.03
    expected = jac.transpose(-1, -2) @ (torch.eye(2, dtype=torch.float64) * cal.Z70.inertia * 1.1) @ jac
    for leg, side in enumerate(("left", "right")):
        for axis, name in enumerate(("pitch", "roll")):
            torch.testing.assert_close(native[1, names.index(f"joint_{side}_ankle_{name}")], expected[0, leg, axis, axis])
