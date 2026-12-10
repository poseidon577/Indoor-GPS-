"""
Markdown tables of every protocol from results/*.json (run after evaluate.py).

    PYTHONPATH=. python experiments/gated/summarize.py --results experiments/gated/results > experiments/gated/results/summary.md
"""
import argparse
import json
import os

import numpy as np

NAMES = {"rss": "RSS trilateration", "paper": "Paper A-DPDOA", "hybrid": "Hybrid solver", "physics_G0": "Hybrid + LOO (rule, no ML)",
         "mlp_nov": "MLP (Nov)", "deepsets_nov": "DeepSets (Nov)", "residual_nov": "Residual DeepSets (Nov)",
         "fallback_alone": "DeepSets fallback alone", "gated_G0": "Gated, rule gate G0", "gated_G1": "**Gated, learned gate G1**",
         "gated_G1_strict": "Gated, G1 at 1% false accept", "gated_G2_soft": "Gated, soft blend G2",
         "oracle_gate": "Gate knowing the true error (reference)"}


def fmt(v, pct=False):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "-"
    return f"{100 * v:.1f}%" if pct else (f"{v:.1f}" if v < 1000 else ">1000")


def table(rows, keys=None):
    keys = keys or [k for k in NAMES if k in rows]
    out = ["| Method | Within 10 cm (of all poses) | Answered | Median cm | P90 cm | P95 cm |", "| --- | --- | --- | --- | --- | --- |"]
    for k in keys:
        if k not in rows:
            continue
        r = rows[k]
        out.append(f"| {NAMES.get(k, k)} | {fmt(r['good_of_all'], True)} | {fmt(r['coverage'], True)} | {fmt(r.get('median_cm'))} | "
                   f"{fmt(r.get('p90_cm'))} | {fmt(r.get('p95_cm'))} |")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--results", required=True); a = ap.parse_args()
    J = lambda p: json.load(open(os.path.join(a.results, p))) if os.path.exists(os.path.join(a.results, p)) else None
    p4 = J("P4.json")
    if p4:
        m, r0 = p4["result"]["mean_over_seeds"], p4["result"]["runs"][0]
        n = len(p4["result"]["runs"])
        print(f"## P4 headline: train on {p4['meta']['train_rooms']} procedural rooms, test on 8 unseen named rooms "
              f"({p4['meta']['test_rows']} poses), mean of {n} seeds\n")
        print("| Method | Within 10 cm | sd | Median cm | P90 cm | P95 cm |\n| --- | --- | --- | --- | --- | --- |")
        for k in NAMES:
            if k in m:
                g = m[k]
                print(f"| {NAMES[k]} | {fmt(g['good_of_all']['mean'], True)} | {100 * g['good_of_all']['sd']:.1f} | "
                      f"{fmt(g.get('median_cm', {}).get('mean'))} | {fmt(g.get('p90_cm', {}).get('mean'))} | {fmt(g.get('p95_cm', {}).get('mean'))} |")
        b = r0["bootstrap"]
        print(f"\nRoom bootstrap (seed 0, 95%): gated G1 {fmt(b['gated_G1_good_of_all'][0], True)}-{fmt(b['gated_G1_good_of_all'][1], True)}, "
              f"hybrid {fmt(b['hybrid_good_of_all'][0], True)}-{fmt(b['hybrid_good_of_all'][1], True)}, "
              f"difference {fmt(b['difference_good_of_all'][0], True)}-{fmt(b['difference_good_of_all'][1], True)}.")
        g = r0["all"]["gated_G1"]
        print(f"\nBranch shares (G1, seed 0): {', '.join(f'{k} {100 * v:.0f}%' for k, v in g['branch_share'].items())}. "
              f"Sigma calibration: {100 * g['inside_1sigma']:.0f}% inside 1 sigma (ideal 39%), {100 * g['inside_2sigma']:.0f}% inside 2 sigma (ideal 86%). "
              f"Gate validation AUC: A {r0['gate_val']['auc_a']:.3f}, B {r0['gate_val']['auc_b']:.3f}. "
              f"Cascade time {1000 * r0['time_per_fix_ms']:.0f} us per pose (batched, CPU).\n")
        print("### Slices (seed 0)\n")
        print("| Slice | Share | Hybrid | Hybrid + LOO rule | Gated G0 | Gated G1 | DeepSets alone |\n| --- | --- | --- | --- | --- | --- | --- |")
        for s, v in r0["slices"].items():
            if s == "per_room":
                continue
            print(f"| {s} | {fmt(v['share'], True)} | " + " | ".join(fmt(v[k]['good_of_all'], True) for k in
                  ("hybrid", "physics_G0", "gated_G0", "gated_G1", "fallback_alone")) + " |")
        print("\n### Per room (seed 0, within 10 cm)\n")
        print("| Room | Hybrid | Gated G1 |\n| --- | --- | --- |")
        for room, v in r0["slices"]["per_room"].items():
            print(f"| {room} | {fmt(v['hybrid']['good_of_all'], True)} | {fmt(v['gated_G1']['good_of_all'], True)} |")
    for p, title in (("P2.json", "P2: November split (train named rooms 1-5, test irregular_cell + narrow_beam_dark)"),):
        d = J(p)
        if d:
            print(f"\n## {title}\n\n" + table(d["result"]))
    d = J("P3.json")
    if d:
        r = d["result"]; rooms = sorted(r)
        ks = ("hybrid", "physics_G0", "gated_G0", "gated_G1", "oracle_gate")
        print("\n## P3: leave one named room out (within 10 cm)\n\n| Room | " + " | ".join(NAMES[k] for k in ks) + " |\n" + "| --- " * (len(ks) + 1) + "|")
        for room in rooms:
            print(f"| {room} | " + " | ".join(fmt(r[room][k]["good_of_all"], True) for k in ks) + " |")
        print("| **mean** | " + " | ".join(fmt(np.mean([r[x][k]["good_of_all"] for x in rooms]), True) for k in ks) + " |")
    d = J("P5.json")
    if d:
        r = d["result"]
        print(f"\n## P5: spatial blocks {r['held_blocks']} never seen in training ({r['n_test']} test poses)\n")
        print(table(r["without_held_blocks"]))
        print("\nSame test poses, trained with all blocks:\n\n" + table(r["with_all_blocks_same_test"]))
    d = J("P6.json")
    if d:
        for k, v in d["result"].items():
            print(f"\n## P6: few-shot, {k} labelled poses per test room added to training\n\n" + table(v))
    d = J("P7.json")
    if d:
        print("\n## P7: stress (ambient light x30-300, blockage probability 0.6), P4 models\n\n" + table(d["result"]["all"]))
    d = J("ablations.json")
    if d:
        print("\n## Ablations (P4, seed 0)\n\n| Variant | Gated G1 within 10 cm | P90 cm | DeepSets on hybrid-rejected poses, within 10 cm |\n| --- | --- | --- | --- |")
        for k, v in d["result"].items():
            print(f"| {k} | {fmt(v['gated_G1']['good_of_all'], True)} | {fmt(v['gated_G1'].get('p90_cm'))} | "
                  f"{fmt(v['hybrid_rejected_fallback']['good_of_all'], True)} |")


if __name__ == "__main__":
    main()
