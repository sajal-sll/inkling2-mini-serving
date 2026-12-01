"""Aggregate measured cells without mixing contexts or treating failures as winners."""
import argparse
import csv
import json
from pathlib import Path
import sys

parser = argparse.ArgumentParser()
parser.add_argument("directory", type=Path)
args = parser.parse_args()
rows = [json.loads(p.read_text()) for p in args.directory.rglob("*.summary.json")]
if not rows:
    sys.exit("No measured summary files found")
keys = sorted(set().union(*(row.keys() for row in rows)))
writer = csv.DictWriter(sys.stdout, fieldnames=keys)
writer.writeheader()
writer.writerows(rows)
