"""Read-only local monitoring of one AMP run (no external services)."""
import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import shutil
import time

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run_pointer", type=Path, required=True)
    parser.add_argument("--exit_file", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--iterations", type=int, default=30000)
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    accumulator, run = None, None
    while True:
        status = {"time": datetime.now(timezone.utc).isoformat(), "target_updates": args.iterations,
                  "disk_free_GiB": shutil.disk_usage(args.output.parent).free / 1024**3}
        if args.run_pointer.exists():
            run = Path(args.run_pointer.read_text().strip())
            status["run_dir"] = str(run)
            if accumulator is None:
                accumulator = EventAccumulator(str(run), size_guidance={"scalars": 1})
            try:
                accumulator.Reload()
                scalars = {tag: accumulator.Scalars(tag)[-1]
                           for tag in accumulator.Tags().get("scalars", []) if accumulator.Scalars(tag)}
                # RSL also logs */time tags against elapsed seconds. Their
                # global_step must never be interpreted as a PPO iteration.
                progress = scalars.get("Perf/total_fps")
                status["iteration"] = progress.step if progress is not None else -1
                status["iteration_source"] = "Perf/total_fps"
                status["updates_completed"] = status["iteration"] + 1
                status["metrics"] = {tag: x.value for tag, x in scalars.items()}
                status["nonfinite_metrics"] = [tag for tag, x in scalars.items() if not math.isfinite(x.value)]
            except Exception as error:
                status["monitor_error"] = repr(error)
            paths = [p for p in run.glob("model_*.pt") if p.stem.removeprefix("model_").isdigit()]
            if paths:
                checkpoint = max(paths, key=lambda p: int(p.stem.removeprefix("model_")))
                status["latest_checkpoint"] = str(checkpoint)
                status["latest_checkpoint_iteration"] = int(checkpoint.stem.removeprefix("model_"))
            status["completion_marker"] = (run / "completed.json").exists()
        status["training_exit_code"] = (
            int(args.exit_file.read_text().strip()) if args.exit_file.exists() else None)
        status["low_disk_space"] = status["disk_free_GiB"] < .5
        temporary = args.output.with_suffix(".tmp")
        temporary.write_text(json.dumps(status, indent=2, allow_nan=True) + "\n")
        temporary.replace(args.output)
        if args.once or status["training_exit_code"] is not None:
            break
        time.sleep(30)


if __name__ == "__main__":
    main()
