"""Train a separate, calibrated R2 reconstruction; never modify historical runs."""
from __future__ import annotations

import argparse
import builtins
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
import traceback
from types import SimpleNamespace

from local_source import prefer_local_source_tree, prepare_agent_cfg_for_local_rsl_rl


def main():
    root, version = prefer_local_source_tree(__file__)
    original = builtins.__import__

    def compatible(name, globals=None, locals=None, fromlist=(), level=0):
        module = original(name, globals, locals, fromlist, level)
        if name == "isaaclab.utils.version" and not hasattr(module, "get_isaac_sim_version"):
            module.get_isaac_sim_version = lambda: SimpleNamespace(major=5, minor=1, patch=0)
        return module

    builtins.__import__ = compatible
    from isaaclab.app import AppLauncher
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run_name", required=True)
    parser.add_argument("--num_envs", type=int, default=1024)
    parser.add_argument("--max_iterations", type=int, default=30000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save_interval", type=int, default=2000)
    parser.add_argument("--audit_steps", type=int, default=0)
    parser.add_argument("--run_pointer", type=Path)
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    if min(args.num_envs, args.max_iterations, args.save_interval) < 1:
        parser.error("Counts must be positive")
    if os.environ.get("BSRL_EXPLICIT_CLOSED_ANKLES", "0") != "0":
        parser.error("This R2 reconstruction requires analytical ankles")
    try:
        launcher = AppLauncher(args, multi_gpu=False)
    finally:
        builtins.__import__ = original
    try:
        train(args, root, version)
    except BaseException:
        traceback.print_exc()
        raise
    finally:
        launcher.app.close()


def train(args, root, version):
    import torch
    from isaaclab.utils.io import dump_yaml
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    from legged_lab.envs import ManagerBasedAmpEnv
    from legged_lab.tasks.locomotion.amp.config.bsrl.bsrl_amp_env_cfg import BSRLAmpEnvCfg
    from legged_lab.tasks.locomotion.amp.config.bsrl.agents.rsl_rl_ppo_cfg import BSRLRslRlOnPolicyRunnerAmpCfg
    from rsl_rl.runners import AMPRunner
    from bsrl_r2_calibrated import configure, runtime_audit

    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    cfg = BSRLAmpEnvCfg()
    agent = prepare_agent_cfg_for_local_rsl_rl(BSRLRslRlOnPolicyRunnerAmpCfg(), version)
    audit = configure(cfg, agent)
    cfg.scene.num_envs = args.num_envs
    cfg.seed = agent.seed = args.seed
    cfg.sim.device = agent.device = args.device
    agent.run_name, agent.max_iterations = args.run_name, args.max_iterations
    agent.save_interval = args.save_interval
    agent.logger = "tensorboard"
    log_dir = root / "logs/rsl_rl" / agent.experiment_name / f"{datetime.now():%Y-%m-%d_%H-%M-%S}_{args.run_name}"
    log_dir.mkdir(parents=True, exist_ok=False)
    cfg.log_dir = str(log_dir)
    cfg.scene.robot.spawn.usd_dir = tempfile.mkdtemp(prefix="bsrl_r2_calibrated_")
    audit.update(pid=os.getpid(), run_dir=str(log_dir), arguments=vars(args), source_sha256={})
    for path in (list((root / "source/legged_lab/legged_lab/assets").glob("bsrl*.py"))
                 + list((root / "source/legged_lab/legged_lab/latent").glob("*.py"))
                 + [root / "scripts/rsl_rl" / n for n in (
                     "train_bsrl_r2_calibrated.py", "bsrl_r2_calibrated.py",
                     "bsrl_robustness_ablation.py", "bsrl_scale01_ablation.py")]
                 + [root / "source/legged_lab/legged_lab/tasks/locomotion/amp/config/bsrl/bsrl_amp_env_cfg.py"]):
        relative = path.relative_to(root)
        target = log_dir / "source" / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
        audit["source_sha256"][str(relative)] = hashlib.sha256(path.read_bytes()).hexdigest()
    (log_dir / "provenance.json").write_text(json.dumps(audit, indent=2, default=str) + "\n")
    if args.run_pointer:
        args.run_pointer.parent.mkdir(parents=True, exist_ok=True)
        args.run_pointer.write_text(str(log_dir) + "\n")
    print(f"[R2_CALIBRATED] Log directory: {log_dir}", flush=True)
    print("[R2_CALIBRATED] Fresh R2 reconstruction, LAFAN; ankle inertia=reference diagonal approximation", flush=True)
    env = ManagerBasedAmpEnv(cfg=cfg)
    try:
        wrapped = RslRlVecEnvWrapper(env, clip_actions=agent.clip_actions)
        runtime = runtime_audit(env, agent)
        (log_dir / "runtime_audit.json").write_text(json.dumps(runtime, indent=2) + "\n")
        dump_yaml(str(log_dir / "params/env.yaml"), cfg)
        dump_yaml(str(log_dir / "params/agent.yaml"), agent)
        from record_latent import restore_templates
        from frozen_run_config import load_saved_config, restore_run_config
        restored_cfg, restored_agent, *_ = restore_templates(
            load_saved_config(log_dir / "params/env.yaml"),
            load_saved_config(log_dir / "params/agent.yaml"), version)
        restored = restore_run_config(restored_cfg, restored_agent, log_dir)
        (log_dir / "restore_audit.json").write_text(json.dumps(restored, indent=2) + "\n")
        print("[R2_CALIBRATED] Runtime gains, motor map, native armature and friction audit passed", flush=True)
        if args.audit_steps:
            for step in range(args.audit_steps):
                action = .1 * torch.randn(args.num_envs, 12, device=args.device)
                wrapped.step(action)
                robot = env.scene["robot"]
                assert torch.isfinite(robot.data.joint_pos).all()
                assert torch.isfinite(robot.data.joint_vel).all()
                for ac in robot.actuators.values():
                    assert torch.isfinite(ac.applied_effort).all()
                ac = robot.actuators["parallel_ankles"]
                assert (ac.motor_friction * ac.transmission.motor_velocity).sum(-1).max() <= 1e-5
            print(f"[R2_CALIBRATED] {args.audit_steps} physics rollout control steps passed", flush=True)
        runner = AMPRunner(wrapped, agent.to_dict(), log_dir=str(log_dir), device=agent.device)
        runner.add_git_repo_to_log(__file__)
        original_save = runner.save

        def guarded_save(path, infos=None):
            if shutil.disk_usage(log_dir).free < 384 * 1024**2:
                raise OSError("Less than 384 MiB free: stopping before checkpoint write; previous checkpoints retained")
            original_save(path, infos)

        runner.save = guarded_save
        runner.learn(num_learning_iterations=args.max_iterations, init_at_random_ep_len=True)
        (log_dir / "completed.json").write_text(json.dumps({"updates": args.max_iterations,
            "last_checkpoint_iteration": args.max_iterations - 1}) + "\n")
        print(f"[R2_CALIBRATED] Completed {args.max_iterations} updates", flush=True)
    except BaseException as error:
        # Capture diagnostics before env.close() destroys the PhysX handles.
        # These are the states at exception time: an audit aggregates 96
        # physics steps, so they need not be the first invalid pose.
        try:
            robot = env.scene["robot"]
            tr = robot.actuators["parallel_ankles"].transmission
            if tr.fault_tracker is not None:
                tr.fault_tracker.write_first(log_dir)
            state = {
                "joint_names": robot.joint_names,
                "joint_pos": robot.data.joint_pos.detach().cpu(),
                "joint_vel": robot.data.joint_vel.detach().cpu(),
                "root_state": robot.data.root_state_w.detach().cpu(),
                "transmission": {name: getattr(tr, name).detach().cpu() for name in (
                    "valid", "ratio", "strength", "response_time", "motor_torque",
                    "motor_velocity", "requested_motor_torque", "joint_torque")},
            }
            if hasattr(robot, "_transmission_audit"):
                state["transmission_audit"] = robot._transmission_audit.detach().cpu()
            torch.save(state, log_dir / "failure_state.pt")
            (log_dir / "failure.json").write_text(json.dumps({
                "error": repr(error), "traceback": traceback.format_exc(),
                "physics_steps": getattr(robot, "_transmission_step", None),
                "state": "failure_state.pt", "state_time": "exception; not necessarily first invalid pose",
                "completed": False,
            }, indent=2) + "\n")
        except Exception as diagnostic_error:
            print(f"[R2_CALIBRATED] Could not save failure state: {diagnostic_error!r}", flush=True)
        raise
    finally:
        env.close()


if __name__ == "__main__":
    main()
