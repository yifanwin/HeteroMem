"""Batch independent V4B sessions on one local model. Each session keeps its own room and calls."""
import argparse
from concurrent.futures import Future, ThreadPoolExecutor
import json
from queue import Empty, Queue
from threading import Semaphore
from time import sleep

import yaml

from heteromem.environment import Room
from heteromem.model import ChatPolicy, VllmPolicy
from heteromem.setup_bench import ROOT
from heteromem.v4.episode import Episode


OUT = ROOT / 'outputs/qwen4-deepseek/v4b-talk/main'


class LocalQueue:
    def __init__(self):
        self.pending = Queue()

    def generate(self, prompt, limit):
        result = Future()
        self.pending.put((prompt, result))
        return result.result(timeout=600)

    def serve(self, model, jobs, limit):
        batch = 0
        while not all(j.done() for j in jobs):
            try:
                items = [self.pending.get(timeout=.2)]
            except Empty:
                continue
            sleep(.05)
            while not self.pending.empty():
                items.append(self.pending.get_nowait())
            batch += 1
            prompts = [p for p, _ in items]
            rows = model.generate_batch(prompts, limit)
            for (_, result), row in zip(items, rows, strict=True):
                result.set_result(dict(row, batch=batch, batch_size=len(rows)))
            if batch % 5 == 1:
                print('batch', batch, len(rows), 'max_output', max(r['output'] for r in rows), 'done', sum(j.done() for j in jobs), flush=True)


class ReviewPolicy(ChatPolicy):
    slots = Semaphore(3)

    def generate(self, prompt, limit):
        with self.slots:
            return super().generate(prompt, limit)


