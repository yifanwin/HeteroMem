"""Constrained next-token policies for local Qwen models."""
from string import ascii_uppercase
from time import perf_counter

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.utils import logging

from .setup_bench import ROOT

logging.set_verbosity_error()
logging.disable_progress_bar()


class Policy:
    def __init__(self, name, device, context):
        path = ROOT / ".models" / name
        source = path if path.exists() else f"Qwen/{name}"
        self.name = name
        self.context = context
        self.tok = AutoTokenizer.from_pretrained(source)
        self.net = AutoModelForCausalLM.from_pretrained(source, dtype=torch.bfloat16).eval().to(device)
        self.ids = [self.tok.encode(c, add_special_tokens=False)[0] for c in ascii_uppercase]

    @torch.inference_mode()
    def choose(self, prompt, n):
        ids = self.tok.apply_chat_template([dict(role="user", content=prompt)],
                                           add_generation_prompt=True, return_dict=False)
        if len(ids) > self.context:
            raise ValueError(f"Prompt exceeds budget: {len(ids)}")
        x = torch.tensor([ids], device=self.net.device)
        torch.cuda.synchronize(self.net.device)
        start = perf_counter()
        scores = self.net(x, use_cache=False, logits_to_keep=1).logits[0, -1, self.ids[:n]]
        probs = scores.float().softmax(-1).tolist()
        duration = perf_counter() - start
        best = max(range(n), key=probs.__getitem__)
        return dict(model=self.name, prompt=prompt, input=len(ids), output=1, seconds=duration,
                    probs=probs, token=ascii_uppercase[best], index=best)
