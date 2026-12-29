"""Exercise the evaluation and allocation APIs on invented properties."""

import numpy as np
from mf_gtnnwr.allocation import potential_savings, retrofit_plans
from mf_gtnnwr.evaluation import score_window, screen_by_area


def main():
    rng = np.random.default_rng(72)
    uid = np.arange(80)
    area = rng.uniform(1500, 9000, len(uid))
    income_group = np.repeat([1, 2, 3, 4], 20)
    income = income_group * 20000 + np.repeat(np.arange(16) % 4 * 3600, 5)
    use = np.array(["office", "school", "residential", "hotel"])[uid % 4]
    inventory = area * rng.lognormal(3.9, 0.55, len(uid)) / 1000
    reports = inventory * rng.lognormal(0, 0.2, len(uid))
    print("Synthetic illustration only")
    print("Prediction metrics", score_window(reports, inventory))
    coverage = screen_by_area(reports, inventory, area, use, uid)
    print(
        f"Reported emissions covered by the selection: {coverage['covered_pct']:.1f}%"
    )
    plans = retrofit_plans(area, inventory, income, income_group, uid, minimum_q1=0.45)
    print("Plan,treated area (m²),annual potential (t CO2e),Q1 potential (t CO2e)")
    for name, a in plans.items():
        delta = potential_savings(area, inventory, a)
        print(
            f"{name},{a.sum():.1f},{delta.sum():.1f},{delta[income_group == 1].sum():.1f}"
        )


if __name__ == "__main__":
    main()
