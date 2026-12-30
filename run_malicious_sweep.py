"""Run the five malicious-client scenarios sequentially through run.py."""

import argparse
import json
import os
import sys
from copy import deepcopy
from pathlib import Path
from tempfile import mkdtemp

from run import prepare_run_config, run_command

MALICIOUS_COUNTS = (0, 3, 5, 7, 9)
ROUNDS = 10


def completed_training(log_path, rounds=ROUNDS):
    """Check server results because Flower can exit zero after a failed run."""
    marker = "TensorBoard experiment: "
    with log_path.open(encoding="utf-8", errors="replace") as log_file:
        for line in log_file:
            if marker in line:
                directory = Path(line.split(marker, 1)[1].strip())
                metrics_path = directory / "metrics.json"
                try:
                    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    return False
                return all(str(round_number) in metrics.get("training", {})
                           for round_number in range(1, rounds + 1))
    return False


def main():
    from fl_defense.detection.defense_config import DETECTION_MODES

    project = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="Validate all scenarios without training")
    parser.add_argument("--cpu", action="store_true", help="Run without GPU reservations")
    parser.add_argument("--rounds", type=int, default=ROUNDS, help="Server rounds per scenario (default %(default)s)")
    parser.add_argument("--direction-detection-mode", choices=DETECTION_MODES,
                        help="Override the direction detector for this sweep only")
    parser.add_argument("--malicious", type=int, choices=MALICIOUS_COUNTS,
                        help="Run a single scenario instead of the full sweep")
    args = parser.parse_args()

    from fl_defense.attacks.config import AttackConfig, assign_attacks
    from fl_defense.data.client_identity import trusted_ids_from_config

    baseline = json.loads((project / "run_config.json").read_text(encoding="utf-8"))
    cases = {}
    counts = MALICIOUS_COUNTS if args.malicious is None else (args.malicious,)
    for count in counts:
        config = deepcopy(baseline)
        if args.direction_detection_mode:
            config["training"]["direction-detection-mode"] = args.direction_detection_mode
        config["training"].update({
            "num-server-rounds": args.rounds,
            "attacks-enabled": True,
            "attacks-num-malicious": count,
            "dataset-dir": str(project / "datasets"),
        })
        if args.cpu:
            config["simulation"]["client-resources-num-gpus"] = 0
        try:
            training = prepare_run_config(config, project)["training"]
            population = training["num-clients"]
            trusted = trusted_ids_from_config(training)
            assignments, _ = assign_attacks(
                population, AttackConfig.from_config(training),
                training.get("clustering-head-client", "client_0"), trusted,
            )
        except (ValueError, KeyError) as error:
            parser.error(f"{count} malicious clients: {error}")
        if len(assignments) != count:
            parser.error(f"Requested {count} malicious clients, but configuration assigns {len(assignments)}")
        print(f"{count}/{population} malicious clients, {len(trusted)} trusted heads, "
              f"{population - len(trusted)} eligible, {args.rounds} rounds, "
              f"direction={training['direction-detection-mode']}", flush=True)
        cases[count] = config

    if args.dry_run:
        return 0

    root = project / "results"
    root.mkdir(exist_ok=True)
    sweep = Path(mkdtemp(prefix="malicious-sweep-", dir=root))
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "-1"} if args.cpu else os.environ
    for count, config in cases.items():
        config_path = sweep / f"malicious-{count}.json"
        log_path = config_path.with_suffix(".log")
        config_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
        print(f"Running {count} malicious clients. Output: {log_path}", flush=True)
        with log_path.open("w", encoding="utf-8") as log_file:
            status = run_command(
                [sys.executable, "-u", str(project / "run.py"), "--config", str(config_path)],
                cwd=project, env=env, stdout=log_file, stderr=log_file,
            )
        if status or not completed_training(log_path, args.rounds):
            print(f"Run did not complete all {args.rounds} rounds. See {log_path}", file=sys.stderr)
            return status or 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
