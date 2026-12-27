"""Account for checkpointed CPU time and forecast the remaining first round."""
import argparse
import json
import re

import numpy as np

from main_table import ORDER, ROOT, SEEDS, prefix


def tally():
    spent = 0.
    complete = []
    counts = {}
    for scene in ORDER:
        counts[scene] = 0
        for index in SEEDS[scene]:
            directory = prefix(scene, index)
            acquire = list(directory.glob("field_*/acquired.json"))
            measure = list(directory.glob("field_*/measured.json"))
            fit = list(directory.glob("fit_leave_*.json"))
            times = [sum(json.loads(path.read_text())["cpu_s"] for path in group)
                     for group in (acquire, measure, fit)]
            spent += sum(times)
            if (directory/"fit.json").exists():
                complete.append((scene, index, times))
                counts[scene] += 1
    return counts, complete, spent


def forecast(complete, spent):
    by_scene = {}
    for scene, _, times in complete:
        by_scene.setdefault(scene, []).append(sum(times))
    if not by_scene:
        return float("nan")
    baseline = np.mean(by_scene["patch"])
    estimate = sum(len(SEEDS[scene])*np.mean(by_scene.get(scene, [baseline])) for scene in ORDER)
    return max(spent, estimate)


def observed_cpu(checkpointed):
    log_names = ("first_acquire.log", "first_measure.log", "gate_seeds.log", "resume.log",
                 "batch_patch.log", "batch_first_round.log")
    total = 0.
    for name in log_names:
        path = ROOT/name
        if path.exists():
            total += sum(float(t) for t in re.findall(r"^(?:user|sys) ([\d.]+)$", path.read_text(), re.M))
    return max(checkpointed, total)


def report():
    counts, complete, spent = tally()
    print("Complete:", counts)
    print(f"Checkpointed CPU: {spent:.1f} seconds ({spent/3600:.3f} core-hours)")
    observed = observed_cpu(spent)
    print(f"With recorded process overhead: {observed:.1f} seconds ({observed/3600:.3f} core-hours)")
    for scene, index, times in complete:
        print(f"{scene:>9} {index:02d}: " + ", ".join(f"{v:.1f}" for v in times) + " s (optical, links, fits)")
    if complete:
        projection = forecast(complete, spent)+observed-spent
        print(f"{len(complete)}/69 cells, weighted forecast {projection/3600:.3f} core-hours.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--next", action="store_true")
    args = cli.parse_args()
    if args.next:
        counts, complete, spent = tally()
        observed = observed_cpu(spent)
        if sum(counts.values()) == 69:
            print("finished")
        elif forecast(complete, spent)+observed-spent > 5*3600 or observed > 5*3600-350:
            print("over_budget")
        elif counts["patch"] < len(SEEDS["patch"]):
            print("patch")
        else:
            print("rest")
    else:
        report()
