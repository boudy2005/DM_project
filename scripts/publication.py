"""Shared data for the report: saved metrics, the dataset and the team list."""
from pathlib import Path
import argparse
import json
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from studentrisk.modeling import high_risk_average_precision
info = json.loads((ROOT / 'docs/project_info.json').read_text(encoding='utf8'))
metrics = json.loads((ROOT / 'artifacts/metrics.json').read_text())
early, mid = [metrics['modes'][m] for m in ('early', 'midyear')]
a, b = [m['best_classifier_test'] for m in (early, mid)]
df = pd.read_csv(ROOT / 'data/processed/students_enriched.csv')
groups = pd.read_csv(ROOT / 'artifacts/cluster_profiles.csv')
fs = pd.read_csv(ROOT / 'artifacts/feature_selection_early.csv')


def options():
    parser = argparse.ArgumentParser()
    parser.add_argument('--team-file', type=Path, help='Private JSON roster with name and id for each student.')
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    folder = (args.out or ROOT/'reports').resolve()
    team = info['team']
    if args.team_file:
        if folder.is_relative_to(ROOT):
            parser.error('Select an output folder outside the public repo for a private roster.')
        team = json.loads(args.team_file.read_text(encoding='utf-8-sig'))
        if len(team) != 6 or len({p['id'] for p in team}) != 6:
            parser.error('Expected six team members with distinct IDs.')
    # Bracketed values in project_info.json are placeholders and are never printed.
    team = [{k: v for k, v in member.items() if not str(v).startswith('[')} for member in team]
    folder.mkdir(parents=True, exist_ok=True)
    return folder, team


def result_rows():
    ap = {mode: high_risk_average_precision(pd.read_csv(ROOT / f'artifacts/test_predictions_{mode}.csv'))
          for mode in ('early', 'midyear')}
    out = []
    for name,m in [('Most frequent / mean',None),('Without grades',early),('With G1 and G2',mid)]:
        # The baseline ranks nothing, so its average precision is the share of High records.
        pr = ap['early'][1] if m is None else ap['midyear' if m is mid else 'early'][0]
        r = (m or early)['best_classifier_test' if m else 'baseline_classifier_test']
        g = (m or early)['best_regressor_test' if m else 'baseline_regressor_test']
        out.append([name,f"{r['macro_f1']:.3f}",f"{r['high_risk_recall']:.3f}",f"{r['high_risk_precision']:.3f}",f'{pr:.3f}',
                    f"{g['mae']:.2f}",f"{g['rmse']:.2f}",f"{g['r2']:.3f}"])
    return out
