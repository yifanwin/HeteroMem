"""Single-letter decisions (V1/V2) and structured actions (V3/V4)."""
from http.client import RemoteDisconnected
import json
import math
import os
import re
from string import ascii_uppercase
from time import perf_counter, sleep
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from .setup_bench import ROOT


def messages(prompt):
    return [dict(role="user", content=prompt)] if isinstance(prompt, str) else prompt


def choice_confidence(output):
    """Locate the first numeric token of the generated JSON choice."""
    try:
        match = re.search(r'"choice"\s*:\s*(-?[0-9]+)', output.text)
        if not match or not output.logprobs:
            return None, None
        offset = 0
        for i, token in enumerate(output.token_ids):
            scores = output.logprobs[i]
            piece = scores[token].decoded_token
            if not isinstance(piece, str) or not output.text.startswith(piece, offset):
                return None, None
            end = offset + len(piece)
            if offset <= match.start(1) < end:
                top = sorted((entry.logprob for entry in scores.values()), reverse=True)
                conf = math.exp(top[0])
                margin = conf - math.exp(top[1]) if len(top) > 1 else conf
                if math.isfinite(conf) and math.isfinite(margin):
                    return conf, margin
                break
            offset = end
    except (AttributeError, KeyError, IndexError, TypeError, ValueError, OverflowError):
        pass
    return None, None


class Policy:
    def __init__(self, name, device, context):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from transformers.utils import logging

        logging.disable_progress_bar()
        path = ROOT / ".models" / name
        self.name = name
        self.context = context
        source = path if path.exists() else f"Qwen/{name}"
        self.tok = AutoTokenizer.from_pretrained(source)
        self.net = AutoModelForCausalLM.from_pretrained(source, dtype=torch.bfloat16).eval().to(device)
        self.ids = [self.tok.encode(c, add_special_tokens=False)[0] for c in ascii_uppercase]

    def choose(self, prompt, n):
        import torch

        ids = self.tok.apply_chat_template(messages(prompt),
                                           add_generation_prompt=True, return_dict=False)
        if len(ids) > self.context:
            raise ValueError(f"Prompt exceeds budget: {len(ids)}")
        x = torch.tensor([ids], device=self.net.device)
        torch.cuda.synchronize(self.net.device)
        start = perf_counter()
        with torch.inference_mode():
            scores = self.net(x, use_cache=False, logits_to_keep=1).logits[0, -1, self.ids[:n]]
        probs = scores.float().softmax(-1).tolist()
        duration = perf_counter() - start
        best = max(range(n), key=probs.__getitem__)
        return dict(model=self.name, prompt=prompt, input=len(ids), output=1, seconds=duration,
                    probs=probs, token=ascii_uppercase[best], index=best)


class VllmPolicy:
    def __init__(self, name, context, max_output=1, gpu_memory_utilization=None, max_num_seqs=1):
        from vllm import LLM

        self.name = name
        self.context = context
        self.template_kwargs = {"enable_thinking": False} if name.startswith("Qwen3-VL-") else {"reasoning_effort": "off"}
        settings = {} if gpu_memory_utilization is None else dict(gpu_memory_utilization=gpu_memory_utilization)
        self.engine = LLM(
            model=str(ROOT / ".models" / name), trust_remote_code=True,
            language_model_only=True, max_model_len=context + max_output, max_num_seqs=max_num_seqs,
            enforce_eager=True, generation_config="vllm", **settings,
        )
        tok = self.engine.get_tokenizer()
        self.ids = []
        for label in ascii_uppercase:
            token, = tok.encode(label, add_special_tokens=False)
            self.ids.append(token)

    def _chat(self, prompt, params):
        start = perf_counter()
        result, = self.engine.chat(
            messages(prompt), sampling_params=params,
            chat_template_kwargs=self.template_kwargs, use_tqdm=False,
        )
        if len(result.prompt_token_ids) > self.context:
            raise ValueError(f"Prompt exceeds budget: {len(result.prompt_token_ids)}")
        return result, perf_counter() - start

    def generate(self, prompt, limit):
        return self.generate_batch([prompt], limit)[0]

    def generate_batch(self, prompts, limit):
        from vllm import SamplingParams
        from vllm.sampling_params import StructuredOutputsParams

        params = SamplingParams(temperature=0, max_tokens=limit, logprobs=5,
                                structured_outputs=StructuredOutputsParams(json_object=True))
        start = perf_counter()
        results = self.engine.chat(
            [messages(p) for p in prompts], sampling_params=params,
            chat_template_kwargs=self.template_kwargs, use_tqdm=False,
        )
        duration = (perf_counter() - start) / len(prompts)
        rows = []
        for prompt, result in zip(prompts, results, strict=True):
            if len(result.prompt_token_ids) > self.context:
                raise ValueError(f"Prompt exceeds budget: {len(result.prompt_token_ids)}")
            output = result.outputs[0]
            conf, margin = choice_confidence(output)
            rows.append(dict(model=self.name, backend="vllm", prompt=prompt, raw=output.text,
                             choice_conf=conf, choice_margin=margin,
                             input=len(result.prompt_token_ids), output=len(output.token_ids),
                             finish=output.finish_reason, seconds=duration))
        return rows

    def choose(self, prompt, n):
        from vllm import SamplingParams

        labels = self.ids[:n]
        params = SamplingParams(temperature=0, max_tokens=1, logprobs=n, logprob_token_ids=labels)
        result, duration = self._chat(prompt, params)
        scores = result.outputs[0].logprobs[0]
        logits = [scores[token].logprob for token in labels]
        peak = max(logits)
        weights = [math.exp(score - peak) for score in logits]
        total = sum(weights)
        best = logits.index(peak)
        return dict(model=self.name, backend="vllm", prompt=prompt,
                    input=len(result.prompt_token_ids), output=1, seconds=duration,
                    probs=[w / total for w in weights], token=ascii_uppercase[best], index=best)


class ChatPolicy:
    def __init__(self, name, base_url, context, *, thinking=False, max_output=None):
        self.name = name
        self.thinking = thinking
        self.max_output = max_output
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.context = context
        self.key = os.getenv("DEEPSEEK_API_KEY") or (ROOT / ".models/.deepseek-key").read_text().strip()

    def _chat(self, prompt, limit, **options):
        body = dict(model=self.name, messages=messages(prompt),
                    temperature=0, max_tokens=limit, thinking={"type": "enabled" if self.thinking else "disabled"}, **options)
        request = Request(self.url, json.dumps(body).encode(), headers={
            "Content-Type": "application/json", "Authorization": f"Bearer {self.key}"})
        start = perf_counter()
        for attempt in range(4):
            try:
                with urlopen(request, timeout=300 if self.thinking else 60) as response:
                    result = json.load(response)
                break
            except (URLError, TimeoutError, RemoteDisconnected) as exc:
                if attempt == 3 or (isinstance(exc, HTTPError) and exc.code < 500 and exc.code != 429):
                    raise
                print(f"API retry {attempt+1}: {exc}", flush=True)
                sleep(2 ** (attempt + 1))
        duration = perf_counter() - start
        usage = result["usage"]
        if usage["prompt_tokens"] > self.context:
            raise ValueError(f"Prompt exceeds budget: {usage['prompt_tokens']}")
        return result, usage, duration, attempt

    def generate(self, prompt, limit):
        result, usage, duration, retries = self._chat(prompt, self.max_output or limit, response_format={"type": "json_object"})
        choice = result["choices"][0]
        row = dict(model=self.name, resolved_model=result["model"], backend="api",
                   prompt=prompt, raw=choice["message"].get("content") or "", seconds=duration,
                   input=usage["prompt_tokens"], output=usage["completion_tokens"],
                   finish=choice.get("finish_reason"), retries=retries, thinking=self.thinking)
        if self.thinking:
            row.update(reasoning_tokens=(usage.get("completion_tokens_details") or {}).get("reasoning_tokens"),
                       reasoning_present=bool(choice["message"].get("reasoning_content")), usage=usage)
        return row

    def choose(self, prompt, n):
        result, usage, duration, _ = self._chat(prompt, 1, logprobs=True, top_logprobs=20)
        choice = result["choices"][0]
        top = choice["logprobs"]["content"][0]["top_logprobs"]
        scores = {item["token"]: math.exp(item["logprob"]) for item in top}
        labels = ascii_uppercase[:n]
        weights = [scores.get(label, 0.) for label in labels]
        total = sum(weights)
        if not total:
            raise ValueError("No valid option in API top_logprobs")
        best = max(range(n), key=weights.__getitem__)
        return dict(model=self.name, resolved_model=result["model"], backend="api",
                    prompt=prompt, input=usage["prompt_tokens"], output=usage["completion_tokens"],
                    seconds=duration, probs=[w / total for w in weights],
                    missing_labels=[c for c in labels if c not in scores],
                    raw_token=choice["message"]["content"], token=labels[best], index=best)
