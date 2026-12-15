"""In-host streaming client for AsyncLLM. It follows Srikar's serving client
(cross_hardware_validation/benchmarks/serving/client.py), whose token-ID check is
specific to OLMoE, and adds token-ID prompts, EOS-terminated requests and chosen-token
log probabilities."""

import asyncio
from time import perf_counter

from cross_hardware_validation.benchmarks.serving.common import digest, metrics


async def consume(stream, spec, start, t0, check, fixed):
    tokens, chunks, arrivals, scores = [], [], [], []
    prompt_len = finish = err = None
    try:
        async for packet in stream:
            now = (perf_counter() - start) * 1e3
            if packet.prompt_token_ids is not None:
                prompt_len = len(packet.prompt_token_ids)
            for delta in packet.outputs:
                if delta.finish_reason is not None:
                    finish = str(delta.finish_reason)
                if not delta.token_ids:
                    continue
                ids = list(delta.token_ids)
                tokens.extend(ids)
                chunks.append(len(ids))
                arrivals.extend([now] * len(ids))
                if check:
                    scores.extend(float(dist[t].logprob)
                                  for t, dist in zip(ids, delta.logprobs, strict=True))
        short = fixed and (finish != "length" or len(tokens) != spec["n"])
        if not prompt_len or not tokens or short:
            raise ValueError(f"Invalid finish={finish}, tokens={len(tokens)}, prompt={prompt_len}")
    except Exception as exc:
        err = f"{type(exc).__name__}: {str(exc)[:500]}"
    return dict(
        id=spec["id"],
        expected=spec["n"] if fixed else len(tokens),
        input_tokens=prompt_len,
        start_ms=(start - t0) * 1000,
        e2e_ms=(perf_counter() - start) * 1000,
        finish=finish,
        error=err,
        tokens=tokens,
        arrivals_ms=arrivals,
        chunks=chunks,
        logprobs=scores,
    )


async def batch(llm, task, key, *, check=False, fixed=True):
    """Closed loop at the task's concurrency. Greedy; `fixed` ignores EOS."""
    from vllm.sampling_params import RequestOutputKind, SamplingParams

    gate = asyncio.Semaphore(task["concurrency"])

    async def run(i, spec):
        params = SamplingParams(temperature=0.0, max_tokens=spec["n"], ignore_eos=fixed,
                                output_kind=RequestOutputKind.DELTA,
                                logprobs=1 if check else None)
        prompt = {"prompt_token_ids": spec["tokens"]} if "tokens" in spec else spec["text"]
        async with gate:
            sent = perf_counter()
            row = await consume(llm.generate(prompt, params, f"{key}-{i}"), spec, sent, start,
                                check, fixed)
            row["sent_ms"] = (sent - start) * 1000
            return row

    start = perf_counter()
    rows = await asyncio.gather(*[run(i, s) for i, s in enumerate(task["requests"])])
    trial = dict(family=task["family"], concurrency=task["concurrency"],
                 repetition=task["repetition"], seconds=perf_counter() - start,
                 request_digest=digest(task), requests=rows)
    trial["metrics"] = metrics(trial)
    return trial
