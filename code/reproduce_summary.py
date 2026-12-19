"""Summarize the archived site-month decisions and Sentinel-1 inventory."""

import argparse
import json
from pathlib import Path

import pandas as pd

ZONES = ["core", "north", "east", "south", "west"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="Directory containing the numbered CSV tables")
    parser.add_argument("--output", type=Path, help="Optional JSON output path")
    args = parser.parse_args()

    decisions = pd.read_csv(args.archive / "10_review_decisions.csv")
    decisions = decisions[decisions.zone.isin(ZONES)]
    by_month = decisions.pivot(index=["site", "date"], columns="zone", values="action")
    priority = by_month[ZONES].eq("Priority")
    inventory = pd.read_csv(args.archive / "26_radar_inventory.csv")
    features = pd.read_csv(args.archive / "06_track_features.csv")
    summary = {
        "core_site_months": int(by_month["core"].count()),
        "core_priority_site_months": int(priority["core"].sum()),
        "adjacent_only_site_months": int((~priority["core"] & priority[ZONES[1:]].any(axis=1)).sum()),
        "zone_months": len(decisions),
        "priority_zone_months": int(decisions.action.eq("Priority").sum()),
        "radar_inventory_rows": len(inventory),
        "unique_radar_products": int(inventory.product_id.nunique()),
        "track_feature_rows": len(features),
    }
    rendered = json.dumps(summary, indent=2)
    if args.output:
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
