"""Run the frozen validation search and then evaluate on the held-out period."""
import argparse
import contextlib
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from analyze_validation import diagnostic_thresholds
from lstm_model import load_checkpoint as load_lstm
from pipeline import LOOKBACK, score, split_samples
from sequence_training import prepare_data, run
from transformer_model import load_checkpoint as load_transformer

SEEDS = [42, 43, 44, 45, 46]
FEATURES = [f'lag_{i}' for i in range(LOOKBACK, 0, -1)]
CANDIDATES = {
    'transformer': ('transformer', .001, None, 0),
    'lstm': ('lstm', .0003, None, 0),
    'rise_x2': ('transformer', .001, 'rise', 1),
    'rise_x4': ('transformer', .001, 'rise', 3),
    'high_x2': ('transformer', .001, 'high', 1),
}
SOURCES = ['run_final.py', 'pipeline.py', 'sequence_training.py', 'transformer_model.py',
           'lstm_model.py', 'analyze_validation.py']


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def fingerprint(data):
    root = Path(__file__).resolve().parent
    return dict(data=digest(data), code={name: digest(root / name) for name in SOURCES})


def write_json(path, values):
    path.write_text(json.dumps(values, indent=2, allow_nan=False), encoding='utf-8')


def summarize(part, predictions, thresholds):
    delta = part.target - part.lag_1
    cutoff = thresholds['large_daily_change']
    groups = {'all': np.ones(len(part), dtype=bool),
              'high_aqi': part.target >= thresholds['high_aqi'],
              'large_rise': delta >= cutoff, 'large_fall': delta <= -cutoff,
              'ordinary': (delta > -cutoff) & (delta < cutoff)}
    rows = []
    for name, runs in predictions.items():
        for group, mask in groups.items():
            actual = part.target.to_numpy()[mask]
            if not len(actual):
                continue
            values = np.asarray(runs)[:, mask]
            error = values - actual
            row = dict(model=name, group=group, days=len(actual), runs=len(runs),
                       MAE=float(np.abs(error).mean()), bias=float(error.mean()))
            if group == 'all':
                metrics = [score(actual, p) for p in values]
                rmse = [m['RMSE'] for m in metrics]
                row.update(RMSE=float(np.mean(rmse)), R2=float(np.mean([m['R2'] for m in metrics])),
                           RMSE_seed_sd=float(np.std(rmse, ddof=1)) if len(runs) > 1 else None)
            rows.append(row)
    return rows


def checkpoint(output, name, seed):
    return output / 'runs' / name / f'seed{seed}' / 'best_model.pt'


def forecast(part, prepared, output, names):
    train = prepared['train']
    linear = make_pipeline(StandardScaler(), LinearRegression())
    linear.fit(train[FEATURES], train.target)
    predictions = dict(persistence=[part.lag_1.to_numpy()],
                       linear_regression=[linear.predict(part[FEATURES])])
    torch.set_num_threads(2)
    for name in names:
        load = load_lstm if name == 'lstm' else load_transformer
        predictions[name] = []
        for seed in SEEDS:
            model, saved = load(checkpoint(output, name, seed))
            mean, scale = saved['scaler']['mean'], saved['scaler']['scale']
            values = part[FEATURES].to_numpy(dtype=np.float32)
            with torch.inference_mode():
                raw = model(torch.tensor((values - mean) / scale).unsqueeze(-1))
            predictions[name].append((raw.numpy() * scale + mean).astype(float))
    return predictions


def select(rows):
    rmse = {r['model']: r['RMSE'] for r in rows if r['group'] == 'all'}
    rise = {r['model']: r['MAE'] for r in rows if r['group'] == 'large_rise'}
    eligible = [name for name, config in CANDIDATES.items() if config[2]
                and rmse[name] <= 1.01 * rmse['transformer']
                and rise.get(name, np.inf) <= .95 * rise.get('transformer', -np.inf)]
    return min(eligible, key=lambda name: (rise[name], rmse[name])) if eligible else 'transformer'


def validate(data, output):
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError('Choose an empty output directory.')
    prepared = prepare_data(data)
    thresholds = diagnostic_thresholds(prepared['daily'])
    plan = dict(fingerprint=fingerprint(data), thresholds=thresholds, seeds=SEEDS,
                candidates=CANDIDATES, test_evaluated=False,
                gate='At least 5% lower validation rise MAE and at most 1% higher overall RMSE.',
                checkpoint_selection='Lowest overall validation RMSE per run')
    write_json(output / 'plan.json', plan)
    for name, (model, lr, group, extra) in CANDIDATES.items():
        for seed in SEEDS:
            args = SimpleNamespace(data=data, output=checkpoint(output, name, seed).parent,
                                   seed=seed, lr=lr, batch_size=32, threads=2, epochs=150, patience=20)
            if group:
                cutoff = thresholds['large_daily_change' if group == 'rise' else 'high_aqi']
                args.weighting = (group, cutoff, extra)
            with (output / f'{name}_{seed}.log').open('w', encoding='utf-8') as log:
                with contextlib.redirect_stdout(log):
                    report = run(args, model)
            print(name, seed, round(report['validation_metrics']['RMSE'], 4), flush=True)
    part = prepared['validation']
    rows = summarize(part, forecast(part, prepared, output, CANDIDATES), thresholds)
    pd.DataFrame(rows).to_csv(output / 'validation_metrics.csv', index=False)
    selected = select(rows)
    names = list(dict.fromkeys(['transformer', 'lstm', selected]))
    paths = [checkpoint(output, name, seed) for name in names for seed in SEEDS]
    write_json(output / 'selection.json', dict(selected=selected, compare=names,
               plan_sha256=digest(output / 'plan.json'),
               checkpoints={p.relative_to(output).as_posix(): digest(p) for p in paths}))
    print('Frozen selection:', selected)


def paired_interval(part, predictions, final, reference, block):
    actual = part.target.to_numpy()
    final_error = np.abs(np.asarray(predictions[final]) - actual).mean(axis=0)
    reference_error = np.abs(np.asarray(predictions[reference]) - actual).mean(axis=0)
    series = pd.Series(final_error - reference_error, index=part.index)
    calendar = series.asfreq('D').to_numpy()
    rng = np.random.default_rng(1800 + block)
    starts = rng.integers(0, len(calendar) - block + 1,
                          size=(3000, int(np.ceil(len(calendar) / block))))
    indices = (starts[:, :, None] + np.arange(block)).reshape(3000, -1)
    draws = np.nanmean(calendar[indices[:, :len(calendar)]], axis=1)
    return dict(block_days=block, estimate=float(series.mean()),
                interval_95=np.quantile(draws, [.025, .975]).tolist())


def audit_missing(prepared, output):
    daily = prepared['daily']
    calendar = split_samples(pd.DataFrame({'target': daily.pm25}), daily.index)
    calendar = calendar.assign(missing=daily.pm25.isna(), month=calendar.index.month,
                               eligible=np.arange(len(calendar)) >= LOOKBACK)
    calendar['excluded'] = calendar.eligible & ~calendar.index.isin(prepared['samples'].index)
    calendar.groupby(['split', 'month']).agg(
        calendar_days=('target', 'size'), missing_days=('missing', 'sum'),
        candidate_windows=('eligible', 'sum'), excluded_windows=('excluded', 'sum')
    ).to_csv(output / 'missing_audit.csv')


def evaluate(data, output):
    destination = output / 'test'
    if destination.exists():
        raise ValueError('This run already has a test output directory.')
    plan = json.loads((output / 'plan.json').read_text(encoding='utf-8'))
    selection = json.loads((output / 'selection.json').read_text(encoding='utf-8'))
    if plan['fingerprint'] != fingerprint(data) or selection['plan_sha256'] != digest(output / 'plan.json'):
        raise ValueError('Data, code or frozen plan changed.')
    for filename, expected in selection['checkpoints'].items():
        if digest(output / filename) != expected:
            raise ValueError(f'Checkpoint changed: {filename}')
    prepared = prepare_data(data)
    part = prepared['samples'].query("split == 'test'")
    destination.mkdir()
    predictions = forecast(part, prepared, output, selection['compare'])
    rows = summarize(part, predictions, plan['thresholds'])
    pd.DataFrame(rows).to_csv(destination / 'metrics.csv', index=False)
    final = selection['selected']
    reference = 'transformer' if final != 'transformer' else 'linear_regression'
    write_json(destination / 'summary.json', dict(
        test_evaluated=True, selected=final, compare_to=reference, days=len(part),
        thresholds=plan['thresholds'],
        paired_mae_block_bootstrap=[paired_interval(part, predictions, final, reference, n)
                                    for n in (7, 14, 28)]))
    frame = part[['target', 'lag_1']].copy()
    for name, runs in predictions.items():
        for seed, values in zip(SEEDS if len(runs) > 1 else ['fixed'], runs):
            frame[f'{name}_{seed}'] = values
    frame.to_csv(destination / 'predictions.csv')
    audit_missing(prepared, destination)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['validate', 'test'])
    parser.add_argument('--data', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    (validate if args.stage == 'validate' else evaluate)(args.data, args.output)
