"""Isolate GPU lifetimes while sharing one interpreter and one immutable run specification."""
from contextlib import nullcontext
import fcntl
import multiprocessing
import os
from config import PROJECT_ROOT, BGE_MODEL_NAME, EMBEDDING_MODEL_NAME
from tool.protocol import FIXED, METHODS, PROFILE
from tool.json_utils import atomic_write_json as write, load_json as read
from tool.provenance import sha256, inputs
from tool.qwen4_runner import source_hashes
from tool import qwen4_api as api
from tool.cohort import cohort


def bind(path, value):
    if path.exists():
        if read(path) != value:
            raise ValueError(f"Changed inputs, code or artifact at {path}. Use a fresh --tag.")
    else:
        write(path, value)


def route(stage, bundle, root, folder):
    from hybridlink import low, router
    folder.mkdir(parents=True, exist_ok=True)
    ready, choices, tokens = (folder/f'{name}.json' for name in ('ready','candidates','tokens'))
    if not ready.exists():
        if stage != 'retrieve' or (folder/'scores').exists():
            raise ValueError("Missing catalog retrieval seal")
        candidates = router.retrieve(bundle, root)
        tokenizer = api.tokenizer_for(PROFILE, download=True)
        job = low.make_job(tokenizer, bundle.name, candidates)
        write(choices, candidates)
        write(tokens, job)
        write(ready, [sha256(choices), sha256(tokens)])
    if read(ready) != [sha256(choices), sha256(tokens)]:
        raise ValueError("Changed routing prompts or tokens")
    if stage == 'retrieve':
        return
    candidates, job = read(choices), read(tokens)
    if [q['id'] for q in bundle.questions] != [c['id'] for c in candidates]:
        raise ValueError("Mismatched routing cohort")
    scores = folder/'scores'
    if stage == 'rerank':
        events = low.score(job, scores)
    else:
        events = [read(scores/f"{r['i']}.json") for r in job['rows']]
    decisions = low.decisions(candidates, job, events)
    output = folder/'database_selection.json'
    if stage == 'predict' and not output.is_file():
        raise ValueError("Missing reranking result")
    bind(output, decisions)
    return decisions


def worker(stage, root, name, method, seeds, options, workers, ep):
    if stage != 'predict' or method in FIXED:
        os.environ.pop('OPENROUTER_API_KEY', None)
    if method in ('embedding','link','autolink'):
        from tool.models import select_pooling_cache
        select_pooling_cache(EMBEDDING_MODEL_NAME if method == 'embedding' else BGE_MODEL_NAME)
    bundle = cohort(name, summaries=method=='single_prompt', **options)
    folder = root/name/METHODS[method]
    spec = dict(checkpoint=sha256(PROJECT_ROOT/'hybridlink/checkpoint.json'), inputs=inputs(bundle), protocol=PROFILE, code=source_hashes(),
                dependencies=sha256(PROJECT_ROOT/'requirements.txt'), method=method, dataset=name)
    if method == 'autolink' and bundle.dialect == 'sqlite':
        spec['snapshots'] = {db:sha256(bundle.base/'databases'/f'{db}.sqlite') for db in bundle.db_by_id}
    bind(folder/'spec.json', spec)
    if method not in ('bm25','single_prompt'):
        from tool.dense import enable_cuda
        enable_cuda()
    if method == 'hybrid_link':
        if len(bundle.databases) < 5:
            raise ValueError("HybridLink Top-5 needs at least five candidate databases")
        selection = route(stage, bundle, root, folder/'routing')
        if stage == 'predict':
            from hybridlink.engine import run
            run(bundle, seeds, workers, output=root, selection=selection, ep=ep)
    elif method == 'sxfmr':
        from baseline.sxfmr.runner import run
        run(root, bundle)
    elif method in FIXED:
        from tool.retrieval_runner import run
        run(root, bundle, method)
    else:
        from tool import qwen4_runner
        from tool.agent_retrieval import persistent_agents
        from tool.recover_generation import sql_turns
        with (sql_turns() if method == 'autolink' else nullcontext()), persistent_agents(root,name,method):
            qwen4_runner.generate(PROFILE, root, bundle, method, seeds, workers, ep)


def execute(tasks, options, workers):
    for _, name, method, _ in tasks:
        if method == 'autolink':
            if name == 'LiveSQLBench':
                from baseline.autolink.database.cluster import check_postgres
                check_postgres()
            else:
                from baseline.autolink.database.explore import SQLiteExplorer
                from tool.datasets import load_databases
                from config import dataset_root
                base = options.get('input_dir') or dataset_root(name)
                SQLiteExplorer(base/'databases', load_databases(base/'db_info.json'))
    ctx = multiprocessing.get_context('spawn')
    for root, name, method, seeds in tasks:
        root.mkdir(parents=True, exist_ok=True)
        with (root/'.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            stages = ('retrieve','rerank','predict') if method == 'hybrid_link' else ('predict',)
            for stage in stages:
                ep = None
                if stage == 'predict' and method not in FIXED:
                    api.credentials()
                    ep = api.endpoint_for(PROFILE)
                    if method == 'hybrid_link' and 'structured_outputs' not in ep['supported_parameters']:
                        raise ValueError('HybridLink requires structured outputs')
                print(name, METHODS[method], stage, flush=True)
                process = ctx.Process(target=worker, args=(stage,root,name,method,seeds,options,workers,ep))
                process.start()
                try:
                    process.join()
                except BaseException:
                    if process.is_alive():
                        process.terminate()
                    process.join()
                    raise
                if process.exitcode:
                    raise SystemExit(f'{name}/{method}/{stage} exited {process.exitcode}')
