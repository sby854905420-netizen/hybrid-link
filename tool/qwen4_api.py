"""One tokenization protocol and one pinned generation route for the paper."""
import hashlib
import json
import os
import tempfile
from pathlib import Path
from time import perf_counter, sleep
import urllib.request

from config import MODEL_CACHE_ROOT
from tool.provenance import sha256
from tool.models import CHECKPOINT
from tool.recover_generation import completion
from tool.requests import request_body, WindowExceeded
from tool.json_utils import atomic_write_json, load_json
from tool.prompt_text import verify_messages

ENDPOINTS = "https://openrouter.ai/api/v1/models/qwen/qwen4-35b-a3b/endpoints"
CHAT = "https://openrouter.ai/api/v1/chat/completions"
TOKENIZER = {name: CHECKPOINT[name] for name in (
    "tokenizer_config.json", "tokenization_qwen4.py", "encoding_qwen4.py", "tiktoken.model")}


def tokenizer_for(profile, *, download=False):
    server = profile["server_selection"]
    path = MODEL_CACHE_ROOT / "q4-tokenizer" / server["revision"]
    path.mkdir(parents=True, exist_ok=True)
    for name, expected in TOKENIZER.items():
        file = path / name
        if not file.is_file() and download:
            url = f"https://huggingface.co/{server['model']}/resolve/{server['revision']}/{name}"
            with urllib.request.urlopen(url, timeout=90) as response:
                raw = response.read()
            if hashlib.sha256(raw).hexdigest() != expected:
                raise ValueError(f"Unexpected tokenizer download: {name}")
            tmp = tempfile.NamedTemporaryFile(dir=path, delete=False)
            try:
                with tmp:
                    tmp.write(raw)
                os.replace(tmp.name, file)
            finally:
                Path(tmp.name).unlink(missing_ok=True)
        if not file.is_file() or sha256(file) != expected:
            raise ValueError(f"Missing/changed tokenizer {file}.")
    os.environ.setdefault("HF_MODULES_CACHE",str(MODEL_CACHE_ROOT/"hf_modules"))
    os.environ.setdefault("TIKTOKEN_CACHE_DIR",str(MODEL_CACHE_ROOT/"tiktoken"))
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(str(path), local_files_only=True, trust_remote_code=True)


def endpoint_for(profile, catalog=None):
    from tool.cohort import REQUIRED
    cfg = profile["generation_request"]
    if (profile["url"] != CHAT or any(profile["server_selection"].get(k)!=v for k,v in REQUIRED.items())
        or cfg != dict(model="qwen/qwen4-35b-a3b", temperature=1., top_p=.95, top_k=20, min_p=0.,
                       presence_penalty=0., repetition_penalty=1., reasoning={"effort":"low"},
                       provider=dict(only=["primeintellect/flex"], quantizations=["fp8"],
                                     require_parameters=True, allow_fallbacks=False))):
        raise ValueError("Unexpected Qwen4 model, quantization, route or sampling")
    if catalog is None:
        with urllib.request.urlopen(ENDPOINTS, timeout=30) as response:
            catalog = json.load(response)["data"]["endpoints"]
    ep, = [e for e in catalog if e["tag"]=="primeintellect/flex" and e["model_id"]==cfg["model"]
           and e["quantization"]=="fp8" and e["service_tier"]=="flex" and e["status"]==0]
    if ep["context_length"] <= 0 or ep["provider_name"]!="PrimeIntellect":
        raise ValueError("Unexpected endpoint")
    request_body(profile,endpoint=ep,method="single_prompt",messages=[dict(role="user",content="test")],
                 prompt_tokens=32,root_seed=profile["seeds"][0],index=0,call=0)
    return ep


def credentials():
    token = os.environ.get("OPENROUTER_API_KEY")
    if not token:
        path = Path.home()/".config/openrouter/api_key"
        if not path.is_file():
            raise RuntimeError("Set OPENROUTER_API_KEY on the generation host")
        token = path.read_text().strip()
    if not token or any(c.isspace() for c in token):
        raise ValueError("Invalid OpenRouter key")
    return token


class Transport:
    """Never route requests through another model, provider or redirect."""
    def __init__(self, token):
        import httpx
        self.client = httpx.Client(headers={"Authorization": "Bearer "+token},
                                   timeout=httpx.Timeout(600., connect=30.), follow_redirects=False)

    def __call__(self, body):
        import httpx
        try:
            response = self.client.post(CHAT, json=body)
        except httpx.TransportError as exc:
            raise RuntimeError("OpenRouter transport interrupted. Check billing before resuming.") from exc
        if response.status_code != 200:
            raise ApiError(response.status_code)
        result = response.json()
        if result.get("error"):
            raise ApiError(result["error"].get("code",500))
        return result

    def close(self):
        self.client.close()


class ApiError(RuntimeError):
    def __init__(self, code):
        self.code = code
        super().__init__(f"OpenRouter returned {code}")


def _completion(response, ep):
    provider = str(response.get("provider","")).lower().replace(" ","")
    models = {ep["model_id"],ep["name"].split(" | ")[-1]}
    if (provider not in ("primeintellect","primeintellectflex") or response.get("model") not in models
            or response.get("quantization","fp8") != "fp8"
            or response.get("service_tier","flex") not in ("flex",None)):
        raise RuntimeError("Unverified OpenRouter response route")
    usage = response["usage"]
    inp, out = usage["prompt_tokens"], usage["completion_tokens"]
    if (any(type(n) is not int or n < 0 for n in (inp,out)) or not inp
            or usage.get("total_tokens",inp+out)!=inp+out):
        raise RuntimeError("Invalid token counters")
    choice, = response["choices"]
    if choice.get("finish_reason") not in ("stop","length"):
        raise RuntimeError("Unavailable model completion")
    text = choice["message"].get("content")
    if text is None and choice["finish_reason"]=="length":
        text = ""
    if not isinstance(text,str):
        raise RuntimeError("Missing response text")
    return dict(response=text, request_id=response["id"], finish_reason=choice["finish_reason"],
                actual_provider=response["provider"], model=response["model"], usage=usage,
                input_tokens=inp, output_tokens=out, total_tokens=inp+out, status="success")


def messages_for(value):
    return [dict(role="user",content=value)] if isinstance(value,str) else value


class QuestionChat:
    """One question, one paired seed. A completed call survives later stage failures."""
    def __init__(self, profile, ep, method, seed, index, tokenizer, transport, folder):
        self.profile, self.ep, self.method, self.seed, self.index = profile, ep, method, seed, index
        self.tokenizer, self.transport, self.folder = tokenizer, transport, folder
        self.requests, self.calls = [], 0
        self.max_input_length = ep["context_length"]
        self.replayed_seconds = 0.

    def count_input_tokens(self, messages):
        return len(self.tokenizer.apply_chat_template(messages_for(messages), add_generation_prompt=True,
                                                     tokenize=True, return_dict=False, reasoning_effort="low", preserve_thinking=True))

    def __call__(self, messages, max_tokens=None, *, call=None):
        call = self.calls if call is None else call
        self.calls = max(self.calls,call+1)
        messages = messages_for(messages)
        verify_messages(messages)
        n = self.count_input_tokens(messages)
        stage = {"single_prompt":("database.selection","schema.linking")}.get(
            self.method,("table.prediction","column.prediction"))
        stage = self.method+".turn" if self.method in ("link","autolink","hybrid_link") else stage[call]
        base = dict(stage=stage, call=call, prompt_tokens_estimate=n, context=self.ep["context_length"],
                    max_tokens=max_tokens, provider_tag=self.ep["tag"], quantization=self.ep["quantization"])
        try:
            body = request_body(self.profile,endpoint=self.ep,method=self.method,messages=messages,
                                prompt_tokens=n,root_seed=self.seed,index=self.index,call=call,max_tokens=max_tokens)
        except WindowExceeded:
            self.requests.append(dict(base,status="over_budget",llm_calls=0,input_tokens=0,output_tokens=0,total_tokens=0))
            raise
        digest = hashlib.sha256(json.dumps(body,sort_keys=True,ensure_ascii=False).encode()).hexdigest()
        base.update(seed=body["seed"], request_sha256=digest, llm_calls=1, max_tokens=body.get("max_tokens"))
        path = self.folder/f"call-{call}.json"
        events = load_json(path) if path.exists() else []
        if any(e["request_sha256"]!=digest for e in events):
            raise ValueError("Resume attempt with changed prompt, call numbering or parameters")
        self.requests.extend(events)
        self.replayed_seconds += sum(e["elapsed_seconds"] for e in events)
        if events and events[-1]["status"]=="success":
            return events[-1]["response"]
        for attempt in range(3):
            start = perf_counter()
            try:
                raw = self.transport(body)
                event = dict(base, **completion(_completion,raw,self.ep))
            except ApiError as exc:
                # Only explicit pre-inference rate limiting is safe to retry automatically.
                if exc.code != 429:
                    raise
                if attempt < 2:
                    sleep(2**attempt)
                event = dict(base,status="rate_limited",http_status=429,input_tokens=0,output_tokens=0,total_tokens=0)
            event.update(elapsed_seconds=perf_counter()-start)
            events.append(event)
            self.requests.append(event)
            atomic_write_json(path,events)
            if event["status"]=="success":
                return event["response"]
        raise ApiError(429)
