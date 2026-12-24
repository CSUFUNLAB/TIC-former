"""Recompute V21 and V22 scores from the separate evidence package."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import confusion_matrix, f1_score
from tic_former_c2_gate import LOADS, combined
from verify_c2_type import score


def c1(root):
    results = []
    for seed in (42, 43, 44):
        d = root / 'historical/C1' / str(seed) / 'all'
        cfg = json.loads((d / 'scale_selection.json').read_text())
        alpha = cfg['grid'][int(np.argmax(cfg['validation']))]
        if alpha != cfg['alpha']:
            raise ValueError('Unexpected validation choice')
        with np.load(d / 'scale_test.npz') as z, np.load(d / 'predictions.npz') as pred:
            logits = z['prior'] + alpha * z['residual']
            labels = (logits[:, 1] >= logits[:, 0]) * (1 + logits[:, 2:].argmax(1))
            np.testing.assert_array_equal(z['y'], pred['y'])
            np.testing.assert_array_equal(labels, (pred['alarm_prob'] >= .5) * pred['type_pred'])
            result = f1_score(z['y'], labels, labels=range(7), average='macro')
        print('C1', seed, 'alpha', alpha, result)
        results.append(result)
    print('C1 mean, sample SD:', np.mean(results), np.std(results, ddof=1))


def c2(root, export):
    d = root / 'combined/C2'
    rows = []
    with (d / 'by_load.csv').open() as f:
        ref = {r['fold']: r for r in csv.DictReader(f) if r['method'] == 'combined'}
    for fold in LOADS:
        scale = json.loads((d / fold / 'selection.json').read_text())['scale']
        with np.load(d / fold / 'predictions.npz') as z:
            if z['gaps'].shape[0] != 3 or z['votes'].shape[0] != 3:
                raise ValueError('Expected three branches')
            alarm = combined(z['gaps'], z['lengths'], scale)
            kind = 1 + z['votes'].mean(0).argmax(1)
            np.testing.assert_array_equal(alarm, z['combined'])
            np.testing.assert_array_equal(kind, z['kind'])
            metrics = score(z['y'], alarm, kind)
            cm = confusion_matrix(z['y'], alarm * kind, labels=range(7))
        for k, v in metrics.items():
            np.testing.assert_allclose(v, float(ref[fold][k]), rtol=0, atol=1e-10)
        rows.append(dict(protocol='C2', fold=fold, scale=scale, **metrics, confusion=json.dumps(cm.tolist())))
        print('C2', fold, metrics['e2e_mf1'])
    value = np.mean([r['e2e_mf1'] for r in rows])
    print('C2 combined four-fold mean:', value)
    if export:
        result = dict(protocol='C2', method='V22 Combined', metric_name='E2E_macro_F1',
                      aggregation='equal mean of four combined folds', mean=value,
                      sample_sd='N/A', paper=.858, abs_gap=abs(value-.858),
                      within_tolerance=abs(value-.858) <= .02, source='historical_branch_outputs')
        for name, records in [('folds', rows), ('scores', [result])]:
            with (d / (name + '.csv')).open('x', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=list(records[0]))
                writer.writeheader()
                writer.writerows(records)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runs', type=Path)
    parser.add_argument('--export-combined', action='store_true')
    args = parser.parse_args()
    c1(args.runs)
    c2(args.runs, args.export_combined)
