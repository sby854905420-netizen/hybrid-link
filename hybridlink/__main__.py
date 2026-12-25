"""Run inference. Generative methods make billable OpenRouter requests unless --plan is set."""
import argparse
import os
from pathlib import Path
import re

from tool.protocol import DATASETS, FIXED, METHODS, PROFILE, ROOT, SEEDS, directory


def plan(args):
    custom = args.input_dir or args.questions or args.question is not None
    if custom and args.dataset == 'all':
        raise ValueError("Choose one dataset profile for custom input")
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', args.tag):
        raise ValueError("Invalid experiment tag")
    if args.workers < 1 or (args.limit is not None and args.limit < 1):
        raise ValueError("Workers and limit must be positive")
    root = ROOT / 'experiments' / args.tag
    for name in DATASETS if args.dataset == 'all' else [args.dataset]:
        for method, label in METHODS.items():
            if args.method not in ('all', label):
                continue
            if method in PROFILE['excluded_methods'].get(name, []):
                if 'all' in (args.dataset, args.method):
                    print(f"Excluded by the paper protocol: {name}/{label}")
                    continue
                raise ValueError(f"{name}/{label} is excluded by the paper protocol")
            if method == 'autolink' and name == 'LiveSQLBench' and args.input_dir:
                raise ValueError("LiveSQLBench AutoLink requires the provided PostgreSQL snapshot")
            if method in FIXED and args.seed and args.method != 'all':
                raise ValueError("Deterministic methods have no seed")
            seeds = [None] if method in FIXED else ([args.seed] if args.seed else SEEDS)
            for seed in seeds:
                path = directory(name, method, seed, root=root)
                if path.resolve() != path:
                    raise ValueError('Refusing output through a symbolic link')
                print(path / 'prediction.json', flush=True)
            yield root, name, method, seeds


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--method', choices=[*METHODS.values(),'all'], required=True)
    parser.add_argument('--dataset', choices=[*DATASETS,'all'], required=True)
    parser.add_argument('--seed', type=int, choices=SEEDS, help='Defaults to all applicable seeds.')
    parser.add_argument('--tag', default='local', help='Resume a matching experiment under run/experiments.')
    parser.add_argument('--workers', type=int, default=1, help='Concurrent API questions')
    parser.add_argument('--limit', type=int)
    parser.add_argument('--input-dir', type=Path, help='Custom catalog in the selected dataset format')
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--questions', type=Path, help='JSON array of unlabeled questions')
    group.add_argument('--question', help='One question')
    parser.add_argument('--plan', action='store_true', help='Print output paths without running anything')
    args = parser.parse_args()
    caller = Path(os.getenv('HYBRIDLINK_CALLER', os.getcwd()))
    for attr in ('input_dir', 'questions'):
        if value := getattr(args, attr):
            setattr(args, attr, (caller/value).resolve())
    try:
        tasks = list(plan(args))
    except ValueError as error:
        parser.error(str(error))
    if args.plan:
        return
    os.umask(0o077)
    from tool.environment import check
    check()
    from hybridlink.pipeline import execute
    inputs = dict(input_dir=args.input_dir, questions=args.questions, question=args.question, limit=args.limit)
    execute(tasks, inputs, args.workers)


if __name__ == '__main__':
    main()
