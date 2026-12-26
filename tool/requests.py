"""Build requests from the pinned OpenRouter profile without invoking a service."""
from copy import deepcopy
import hashlib

from config import MAX_GENERATION_TOKENS
class WindowExceeded(ValueError):
    """Record the stage, actual rendered size and endpoint limit with the outcome."""


def request_body(profile, *, endpoint, method, messages, prompt_tokens, root_seed,
                 index, call, max_tokens=None):
    """Preflight each actual request, including the predicted database's full schema."""
    body = deepcopy(profile['generation_request'])
    if (endpoint['model_id'] != body['model'] or endpoint['tag'] not in body['provider']['only']
            or endpoint['quantization'] not in body['provider']['quantizations']):
        raise ValueError("Endpoint differs from pinned profile")
    if endpoint.get("status", 0) != 0 or body.get("reasoning", {}).get("effort") != "low":
        raise ValueError("Endpoint unavailable or Low setting changed")
    if root_seed not in profile['seeds'] or index < 0 or call < 0:
        raise ValueError("Unexpected root seed or request index")
    if not isinstance(prompt_tokens, int) or prompt_tokens <= 0:
        raise ValueError("Missing rendered input length")
    if method == 'single_prompt':
        max_tokens = MAX_GENERATION_TOKENS if max_tokens is None else max_tokens
    elif method == 'link' and max_tokens is None:
        max_tokens = 4096
    elif method not in ('autolink','link','hybrid_link','sql_generation'):
        raise ValueError("Not a generation method")
    window = endpoint['context_length']
    if max_tokens is not None:
        if max_tokens < 1 or max_tokens > (endpoint.get('max_completion_tokens') or window):
            raise ValueError("Unsupported completion budget")
        body['max_tokens'] = max_tokens
    if (prompt_tokens + (max_tokens or 1) > window or
            prompt_tokens > (endpoint.get('max_prompt_tokens') or window)):
        raise WindowExceeded(f"Actual input {prompt_tokens} and output allowance exceed context window {window}")
    salt = f"{root_seed}|{index}|{call}".encode()
    seed = int.from_bytes(hashlib.sha256(salt).digest()[:4], 'big') & 0x7fffffff
    body.update(messages=messages, seed=seed)
    needed = (body.keys() - {'messages','model','provider'})
    needed.add('reasoning_effort')
    missing = needed - set(endpoint['supported_parameters'])
    if missing:
        raise ValueError(f"Unsupported generation fields {sorted(missing)}")
    return body
