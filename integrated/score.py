"""Teacher-forced bits/byte through a vLLM OpenAI-compatible server.

Uses ``/v1/completions`` with ``echo=true, max_tokens=0, logprobs=1``:
the response carries the prompt tokens and their logprobs, so the target
continuation can be scored without sampling and without a client-side
tokenizer. Token text offsets are character offsets; cuts are aligned to a
newline so the first target token starts exactly at the prefix boundary.
"""
from __future__ import annotations

import json
import math
import time
import urllib.request
from pathlib import Path


class ScoreError(RuntimeError):
    pass


def completion_echo(base_url: str, model: str, prompt: str, timeout: float = 300.0,
                    retries: int = 2) -> dict:
    body = json.dumps({
        "model": model,
        "prompt": prompt,
        "max_tokens": 0,
        "echo": True,
        "logprobs": 1,
        "temperature": 0,
    }).encode()
    last = None
    for attempt in range(retries + 1):
        try:
            req = urllib.request.Request(
                base_url.rstrip("/") + "/v1/completions", data=body,
                headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.loads(r.read())
        except Exception as e:  # bounded retry, recorded
            last = e
            time.sleep(2 * (attempt + 1))
    raise ScoreError(f"completion failed after {retries + 1} attempts: {last!r}")


def target_bits(response: dict, prefix_chars: int, target_nchars: int,
                target_nbytes: int) -> dict:
    """Sum target-token logprobs from the echoed prompt.

    Seam rule (same as train/ftread/run_nll.py): a token is charged once iff
    its character span intersects [prefix_chars, prefix_chars + target_nchars).
    A token that starts before the boundary and ends after it is charged in
    full; prefix tokens are not. This is the validated byte-bpb convention.
    """
    choice = response["choices"][0]
    lp = choice.get("logprobs")
    if not lp or "text_offset" not in lp or "token_logprobs" not in lp:
        raise ScoreError("response lacks echo logprobs")
    offsets = lp["text_offset"]
    token_logprobs = lp["token_logprobs"]
    tokens = lp.get("tokens") or []
    if len(tokens) != len(offsets):
        raise ScoreError("token/offset length mismatch")
    target_end = prefix_chars + target_nchars
    vals = []
    first = None
    seam = False
    for i, s in enumerate(offsets):
        if i == 0:
            continue
        e = offsets[i + 1] if i + 1 < len(offsets) else s + len(tokens[i])
        if e <= prefix_chars or s >= target_end:
            continue
        if token_logprobs[i] is None:
            continue
        if first is None:
            first = i
            seam = s < prefix_chars
        vals.append(token_logprobs[i])
    if not vals:
        raise ScoreError("no scored target tokens")
    return {
        "bits": -sum(vals) / math.log(2),
        "tokens": len(vals),
        "aligned": not seam,
        "token_start": first,
        "prompt_tokens": len(token_logprobs),
        "target_nbytes": target_nbytes,
    }


def target_bits_spans(response: dict, spans: list[tuple[int, int]],
                      target_nbytes: int) -> dict:
    """Sum logprobs of tokens intersecting any target character span.

    Used for refresh: blocks are interleaved between target segments, so the
    scored tokens are a union of spans, not one suffix. A token that touches
    two spans (possible only when a block is empty) is charged once.
    """
    choice = response["choices"][0]
    lp = choice.get("logprobs")
    if not lp or "text_offset" not in lp or "token_logprobs" not in lp:
        raise ScoreError("response lacks echo logprobs")
    offsets = lp["text_offset"]
    token_logprobs = lp["token_logprobs"]
    tokens = lp.get("tokens") or []
    if len(tokens) != len(offsets):
        raise ScoreError("token/offset length mismatch")
    spans = [(a, b) for a, b in spans if b > a]
    vals = []
    for i, s in enumerate(offsets):
        if i == 0:
            continue
        e = offsets[i + 1] if i + 1 < len(offsets) else s + len(tokens[i])
        if token_logprobs[i] is None:
            continue
        if any(e > a and s < b for a, b in spans):
            vals.append(token_logprobs[i])
    if not vals:
        raise ScoreError("no scored target tokens")
    return {
        "bits": -sum(vals) / math.log(2),
        "tokens": len(vals),
        "prompt_tokens": len(token_logprobs),
        "target_nbytes": target_nbytes,
    }


def score_prompt_spans(base_url: str, model: str, prompt: str,
                       spans: list[tuple[int, int]], target_nbytes: int,
                       timeout: float = 300.0) -> dict:
    response = completion_echo(base_url, model, prompt, timeout)
    scored = target_bits_spans(response, spans, target_nbytes)
    scored["bpb"] = scored["bits"] / target_nbytes
    scored["response"] = response
    return scored


def score_prompt(base_url: str, model: str, prefix: str, target: bytes,
                 timeout: float = 300.0) -> dict:
    target_text = target.decode("utf-8")
    response = completion_echo(base_url, model, prefix + target_text, timeout)
    scored = target_bits(response, len(prefix), len(target_text), len(target))
    scored["bpb"] = scored["bits"] / len(target)
    scored["response"] = response
    return scored
