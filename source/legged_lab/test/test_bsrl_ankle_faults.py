"""Failure isolation, first-input evidence, and numerical stop semantics."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace
import pytest
import torch
from test_bsrl_ankle_transmission import Transmission

path = Path(__file__).resolve().parents[1] / "legged_lab/assets/bsrl_ankle_faults.py"
spec = importlib.util.spec_from_file_location("ankle_fault_test", path)
faults = importlib.util.module_from_spec(spec)
spec.loader.exec_module(faults)


def make_transmission():
    tr = Transmission(3)
    tr.fault_tracker = faults.AnkleFaultTracker(tr.ratio)
    return tr


def test_transient_fault_latches_exact_input_and_isolates_environment(tmp_path):
    tr = make_transmission()
    q = torch.zeros(3, 2, 2)
    dq = torch.ones_like(q)
    request = torch.full_like(q, 12.)
    inverse = tr.geometry.inverse_kinematics
    def fail_one(pose):
        motor, valid = inverse(pose)
        valid[1, 0] = False
        return motor, valid
    tr.geometry.inverse_kinematics = fail_one
    tr.compute(q, dq, request)
    tracker = tr.fault_tracker
    assert tracker.pending.any(-1).tolist() == [False, True, False]
    assert torch.count_nonzero(tr.joint_torque[1]) == 0
    assert torch.count_nonzero(tr.joint_torque[[0, 2]]) > 0
    tr.geometry.inverse_kinematics = inverse
    tr.compute(q + .01, dq * 2, request * 2)
    assert tr.valid.all()  # geometric recovery cannot erase the episode failure
    assert tracker.pending[1, 0]
    assert tracker.first_step[1, 0] == 1
    torch.testing.assert_close(tracker.first["q"][1, 0], q[1, 0])
    torch.testing.assert_close(tracker.first["dq"][1, 0], dq[1, 0])
    assert torch.count_nonzero(tr.joint_torque[1]) == 0
    tracker.write_first(tmp_path)
    saved = (tmp_path / "first_ankle_fault.json").read_bytes()
    tr.reset(torch.tensor([1]))
    assert not tracker.pending.any()
    assert tracker.first_step[1, 0] == 1
    tr.compute(q, dq, request)
    assert torch.count_nonzero(tr.joint_torque[1]) > 0
    tracker.write_first(tmp_path)
    assert (tmp_path / "first_ankle_fault.json").read_bytes() == saved


def test_nonfinite_command_stops_run_before_rl_transition(tmp_path):
    tr = make_transmission()
    q = torch.zeros(3, 2, 2)
    request = q.clone()
    request[2, 1, 0] = float("nan")
    tr.compute(q, q, request)
    assert torch.isfinite(tr.joint_torque).all()
    robot = SimpleNamespace(data=SimpleNamespace(root_state_w=torch.zeros(3, 13),
                                                joint_pos=q, joint_vel=q),
                            actuators={"parallel_ankles": SimpleNamespace(
                                transmission=tr, applied_effort=tr.joint_torque)})
    env = SimpleNamespace(scene={"robot": robot}, cfg=SimpleNamespace(log_dir=tmp_path), extras={})
    with pytest.raises(RuntimeError, match="Global numerical failure"):
        faults.terminate_invalid_ankle(env)
    assert (tmp_path / "first_ankle_fault.json").is_file()
