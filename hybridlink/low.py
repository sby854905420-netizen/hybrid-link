"""Single GPU FP8 scoring. Only numeric scores and usage leave the worker."""
import math
import os
import hashlib
import json
import time
from tool.json_utils import atomic_write_json, load_json
from tool.protocol import PROFILE
from tool.models import reranker
from hybridlink.router import SELECTOR_SOURCE, VIEWS, label_ids, fuse

SPEC = PROFILE['server_selection']
MODEL, REV = SPEC['model'], SPEC['revision']
ROOT_SEED = PROFILE['seeds'][0]
CAP = 32768
WINDOW = 49152
SAMPLING = dict(temperature=1.,top_p=.95,top_k=20,min_p=0.,presence_penalty=0.,repetition_penalty=1.)


def digest(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True).encode()).hexdigest()


def answer(output,job):
    # Do not save generated text, reasoning token IDs or intermediate scores.
    ids=output.token_ids
    if ids.count(job['close']) != 1 or ids.index(job['close'])+1>=len(ids):
        return dict(status='no_answer',output_tokens=len(ids),finish=output.finish_reason)
    pos=ids.index(job['close'])+1
    if (output.logprobs is None or pos >= len(output.logprobs) or not output.logprobs[pos]
            or any(k not in output.logprobs[pos] for k in job['labels'])):
        raise ValueError('Missing final-position raw logits for A through E')
    values=[float(output.logprobs[pos][k].logprob) for k in job['labels']]
    if not all(map(math.isfinite,values)):
        raise ValueError('Missing unfiltered choice scores')
    return dict(status='success',logits=values,thinking_tokens=pos-1,output_tokens=len(ids),finish=output.finish_reason)


class RequestTimer:
    """Observe vLLM's offline generate loop without changing its scheduler or sampler."""
    def __init__(self, engine, clock=time.perf_counter_ns):
        self.started = {}
        self.finished = {}
        add, step = engine.add_request, engine.step

        def submit(request_id, *args, **kwargs):
            # The return value is randomized internally. Output uses this external ID.
            if request_id in self.started:
                raise ValueError('Repeated request ID')
            self.started[request_id] = clock()
            return add(request_id, *args, **kwargs)

        def advance(*args, **kwargs):
            outputs = step(*args, **kwargs)
            done = clock()
            for out in outputs:
                if out.finished:
                    if out.request_id not in self.started or out.request_id in self.finished:
                        raise ValueError('Unexpected vLLM completion')
                    self.finished[out.request_id] = done
            return outputs

        engine.add_request, engine.step = submit, advance

    def receipt(self, out):
        key = out.request_id
        start, end = self.started.pop(key), self.finished.pop(key)
        if end <= start or not out.finished or len(out.outputs) != 1:
            raise ValueError('Invalid per-request measurement')
        return dict(request_id=key,submitted_ns=start,finished_ns=end,
                    elapsed_seconds=(end-start)/1e9,llm_calls=1,
                    input_tokens=len(out.prompt_token_ids),
                    total_tokens=len(out.prompt_token_ids)+len(out.outputs[0].token_ids),
                    cached_tokens=getattr(out,'num_cached_tokens',None))


def make_job(tokenizer, dataset, candidates):
    close = tokenizer.convert_tokens_to_ids('</think>')
    eos = tokenizer.eos_token_id
    if tokenizer.decode([close]) != '</think>' or not isinstance(eos,int):
        raise ValueError('Incorrect Qwen4 control tokens')
    labels = label_ids(tokenizer)
    rows = []
    for i,c in enumerate(candidates):
        ids = tokenizer.apply_chat_template([dict(role='user',content=c['prompt'])],tokenize=True,
                    add_generation_prompt=True,return_dict=False,enable_thinking=True,reasoning_effort='low')
        if (not tokenizer.decode(ids).endswith('assistant\n<think>') or
                'effort is set to low.' not in tokenizer.decode(ids[:15])):
            raise ValueError('Low reasoning template not active')
        if len(ids)+CAP > WINDOW:
            raise ValueError(f'Routing prompt {i} exceeds the {WINDOW}-token window')
        seed = int(digest([ROOT_SEED,dataset,c['id']])[:8],16) & 0x7fffffff
        rows.append(dict(i=i,ids=list(ids),seed=seed))
    return dict(labels=labels,close=close,eos=eos,rows=rows,model=MODEL,revision=REV,
                sampling=SAMPLING,effort='low',root_seed=ROOT_SEED)


def load_engine():
    import torch
    from vllm import LLM
    if torch.cuda.get_device_capability(0) < (8,9):
        raise RuntimeError("The local reranker needs a CUDA device with native FP8 support")
    free,total = torch.cuda.mem_get_info(0)
    # Pinned shards total ~56 GiB. Leave room for activation, graph and KV allocations.
    budget = min(.92*total,free-2*2**30)
    if budget < 68*2**30:
        raise RuntimeError(f"Only {free/2**30:.1f} GiB free. Need a 68 GiB vLLM budget for FP8 and KV cache")
    path = reranker(SPEC)
    # Spawned model workers may use only the already verified local weights.
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'
    sequence_limit = min(48, max(1, int(budget / 2**30) - 60))
    llm = LLM(model=str(path), tensor_parallel_size=1,model_impl='vllm',
              language_model_only=True,trust_remote_code=True,skip_tokenizer_init=True,
              max_model_len=WINDOW,max_num_seqs=sequence_limit,
              max_num_batched_tokens=8192,gpu_memory_utilization=budget/total,
              enable_chunked_prefill=True,logprobs_mode='raw_logits',
              generation_config='vllm',disable_log_stats=True)
    cfg = llm.llm_engine.model_config
    if cfg.quantization not in ('fp8','fp8_per_block','finegrained_fp8') or cfg.logprobs_mode != 'raw_logits':
        llm.llm_engine.engine_core.shutdown()
        raise RuntimeError("Missing FP8 weights or raw logit support")
    return llm


def validate(event, row):
    failed = event['status'] == 'model_error'
    if (event['status'] not in ('success','model_error') or event['key'] != digest(row)
            or not 1 <= event['output_tokens'] <= CAP
            or event['elapsed_seconds'] != (event['finished_ns']-event['submitted_ns'])/1e9
            or event['input_tokens'] != len(row['ids']) or event['seed'] != row['seed']
            or (failed and ('logits' in event or event['reason'] not in ('no_answer','length')))
            or (not failed and (event['finish'] != 'stop' or len(event['logits']) != 5
                                or not all(map(math.isfinite,event['logits']))))
            or event['llm_calls'] != 1 or event['total_tokens'] != event['input_tokens']+event['output_tokens']
            or (not failed and not 0 <= event['thinking_tokens'] <= event['output_tokens']-2 <= CAP-2)
            or not 0 < event['elapsed_seconds'] < math.inf):
        raise ValueError(f"Invalid database score at row {row['i']}")


def score(job, folder):
    """Checkpoint bounded batches. Never decode or persist generated content."""
    from vllm import SamplingParams
    rows = job['rows']
    todo = []
    for row in rows:
        path = folder/f"{row['i']}.json"
        if path.exists():
            validate(load_json(path),row)
        else:
            todo.append(row)
    if todo:
        llm = load_engine()
        try:
            timer = RequestTimer(llm.llm_engine)
            todo.sort(key=lambda r:-len(r['ids']))
            for start in range(0,len(todo),64):
                batch = todo[start:start+64]
                params = [SamplingParams(**SAMPLING,max_tokens=CAP,seed=r['seed'],detokenize=False,
                          stop_token_ids=[job['eos']],logprob_token_ids=job['labels']) for r in batch]
                outputs = llm.generate([dict(prompt_token_ids=r['ids']) for r in batch],
                                       sampling_params=params,use_tqdm=False)
                for r,out in zip(batch,outputs,strict=True):
                    if list(out.prompt_token_ids) != r['ids']:
                        raise ValueError('Mismatched routing request')
                    result = answer(out.outputs[0],job)
                    if result['status'] != 'success' or result['finish'] != 'stop':
                        if result['finish'] not in ('stop','length'):
                            raise ValueError(f"Unexpected engine finish at row {r['i']}")
                        result = dict(status='model_error',reason='length' if result['finish']=='length' else 'no_answer',
                                      output_tokens=result['output_tokens'],finish=result['finish'])
                    event = dict(result,seed=r['seed'],key=digest(r),**timer.receipt(out))
                    validate(event,r)
                    atomic_write_json(folder/f"{r['i']}.json",event)
                print("GPU scoring",min(start+64,len(todo)),len(todo),flush=True)
        finally:
            llm.llm_engine.engine_core.shutdown()
    return [load_json(folder/f"{r['i']}.json") for r in rows]


def decisions(candidates, job, events):
    fingerprint = digest([job,events,SPEC,VIEWS])
    routes = []
    for c,r,event in zip(candidates,job['rows'],events,strict=True):
        validate(event,r)
        db = fuse(c,event['logits']) if event['status']=='success' else None
        receipt = dict(event,stage='database.selection',
                       prompt_sha256=hashlib.sha256(c['prompt'].encode()).hexdigest())
        usage = dict(sample_elapsed_seconds=c['retrieval_seconds']+event['elapsed_seconds'],
                     llm_calls=1,llm_total_tokens=event['total_tokens'],requests=[receipt])
        routes.append(dict(id=c['id'],predicted_db_id=db,status=event['status'],selector_source=SELECTOR_SOURCE,
                           run_sha256=fingerprint,efficiency=usage))
    return routes
