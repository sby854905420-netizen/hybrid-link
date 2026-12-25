"""Check paper files and identities. Optionally verify both sides of the migration."""
import argparse
import csv
import os
import json
from pathlib import Path
from config import PROJECT_ROOT, dataset_root
from tool.protocol import ROOT, DATASETS, METHODS, PROFILE, directory
from tool.provenance import sha256


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def check_cohorts():
    ids = read(ROOT / 'question_ids.csv')
    if len(ids) != sum(DATASETS.values()):
        raise ValueError('Unexpected question count')
    for name, size in DATASETS.items():
        paper = dataset_root(name) / 'paper'
        mapping = json.loads((paper/'id_map.json').read_bytes())
        ordered = [r for r in ids if r['dataset'] == name]
        expected = [r['id'] for r in ordered]
        excluded = set(PROFILE['excluded_ids']) if name == 'LiveSQLBench' else set()
        if (len(set(expected)) != size or len(ordered) != size or
                len(set(mapping.values())) != len(mapping) or
                set(mapping) - {r['original_id'] for r in ordered} != excluded or
                any(int(r['position_1based']) != i or mapping[r['original_id']] != r['id']
                    for i, r in enumerate(ordered, 1))):
            raise ValueError(f'Invalid ID mapping for {name}')
        for item in ('questions', 'targets'):
            if [r['id'] for r in json.loads((paper/(item+'.json')).read_bytes())] != expected:
                raise ValueError(f'Invalid {name} {item} order')
    return len(ids)


def checked_path(base, relative):
    path = (base / relative).resolve(strict=True)
    if not path.is_relative_to(base) or not path.is_file():
        raise ValueError(relative)
    return path


def check_dependencies(source, hybrid):
    sources = {'MDBLink': source, 'HybridLink': hybrid}
    rows = read(ROOT/'dependencies.csv')
    for row in rows:
        path = checked_path(PROJECT_ROOT, row['destination'])
        if sha256(path) != row['sha256'] or path.stat().st_size != int(row['bytes']):
            raise ValueError(row['destination'])
        base = sources[row['origin']]
        if base:
            original = checked_path(base, row['source'])
            if original.samefile(path) or sha256(original) != (row.get('source_sha256') or row['sha256']):
                raise ValueError(row['source'])
    return len(rows)


def check_components():
    rows = read(ROOT/'components.csv')
    if len({r['destination'] for r in rows}) != 11:
        raise ValueError('Incomplete upstream source or tokenizer cache inventory')
    for row in rows:
        path = checked_path(PROJECT_ROOT, row['destination'])
        if path.stat().st_size != int(row['bytes']) or sha256(path) != row['sha256']:
            raise ValueError(row['destination'])
        if row['origin'].startswith('tool/') and sha256(checked_path(PROJECT_ROOT, row['origin'])) != row['sha256']:
            raise ValueError(row['origin'])
    return len(rows)


def audit(source=None, hybrid=None):
    hashes = {}
    total = 0
    for row in read(ROOT/'migration.csv'):
        rel = row['destination']
        path = checked_path(PROJECT_ROOT, rel)
        if rel in hashes or path.stat().st_size != int(row['bytes']) or sha256(path) != row['sha256']:
            raise ValueError(f'Invalid destination {rel}')
        if source:
            original = checked_path(source, row['source'])
            if path.samefile(original) or sha256(original) != row['sha256']:
                raise ValueError(f'Invalid source or shared file {rel}')
        hashes[rel] = row['sha256']
        total += int(row['bytes'])
    for base, dirs, files in os.walk(PROJECT_ROOT):
        if Path(base) == PROJECT_ROOT:
            dirs[:] = [d for d in dirs if d not in ('.git', '.venv')]
        for item in dirs + files:
            p = Path(base) / item
            if p.is_symlink() and not p.resolve(strict=True).is_relative_to(PROJECT_ROOT):
                raise ValueError(f'External link {p}')
    old = read(ROOT/'evidence/handoff/manifest.csv')
    new = read(ROOT/'manifest.csv')
    paths, counts, skipped = set(), {'01_Main':0, '02_Ablation':0}, []
    for previous, current in zip(old, new, strict=True):
        file = current.pop('prediction_file')
        previous.pop('prediction_file')
        if previous != current:
            raise ValueError('Changed handoff metadata')
        dataset, name = current['dataset'], current['method_or_variant']
        if not file:
            skipped.append((dataset, name))
            continue
        group = current['group']
        method, variant = (name, None) if group == '01_Main' else ('hybrid_link', name)
        seed = int(current['seed']) if current['seed'] else None
        wanted = directory(dataset, method, seed, variant) / 'prediction.json'
        if (wanted != ROOT / file or hashes.get('run/'+file) != current['sha256'] or
                int(current['question_count']) != DATASETS[dataset]):
            raise ValueError(f'Invalid manifest entry {file}')
        counts[group] += 1
        paths.add(file)
    if (len(paths), *counts.values(), skipped) != (165,57,120,[('Spider2','autolink')]):
        raise ValueError('Unexpected experiment coverage')
    if source:
        previous = json.loads((source/'configs/qwen4.json').read_bytes())
        for key in ('campaign','generation_request','seeds','retrieval_top_k','datasets','autolink'):
            if previous[key] != PROFILE[key]:
                raise ValueError(f'Changed study settings: {key}')
    return dict(source_verified=bool(source), hybrid_source_verified=bool(hybrid),
                dependencies=check_dependencies(source, hybrid), components=check_components(),
                independent_files=len(hashes), bytes=total,
                questions=check_cohorts(), datasets=DATASETS, baselines=len(METHODS)-1,
                main_runs=counts['01_Main'], paired_runs=counts['02_Ablation'],
                prediction_files=len(paths), excluded=skipped, external_links=0)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, help='MDBLink source directory, read-only')
    parser.add_argument('--hybrid-source', type=Path, help='HybridLink source directory, read-only')
    args = parser.parse_args()
    print(json.dumps(audit(args.source.resolve(strict=True) if args.source else None,
                           args.hybrid_source.resolve(strict=True) if args.hybrid_source else None), indent=2))
