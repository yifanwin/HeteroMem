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


def freeze():
    cases = json.loads((ROOT / "cases/v4b.json").read_text())
    pairs = [(case, seed) for seed in range(3) for case in cases]
    pairs.insert(0, pairs.pop(pairs.index(("bdececa9", 0))))
    config = yaml.safe_load((ROOT / "configs/v4.yaml").read_text())
    plan = dict(config=dict(config, profile="v4", suite="v4b"), group="mixed",
                arms=["base","dialogue","shared","routed","team"], pairs=pairs,
                communication_version=2, primary="native win, paired by case and seed",
                stop="native win, blocked, call or step limit")
    OUT.mkdir(exist_ok=True, parents=True)
    with (OUT / "plan.json").open("x") as f:
        json.dump(plan, f, indent=2)


def config_for(plan, arm):
    cfg = plan['config']
    return cfg if arm == 'base' else dict(cfg,variant=arm,communication_version=plan["communication_version"])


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


def run(job, policies, zones):
    arm, case, seed, cfg, path = job
    room = Room(case, zones[case], f'{arm}-{seed}')
    trace = Episode(room, cfg, 'mixed', policies, seed).trace(case, 'mixed', seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.partial')
    tmp.write_text(json.dumps(trace, ensure_ascii=False))
    tmp.replace(path)
    print(arm, case, seed, trace['stop'], len(trace['calls']), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--freeze', action='store_true')
    parser.add_argument('--pilot', action='store_true')
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--shard', nargs=2, type=int, default=(0, 1))
    args = parser.parse_args()
    if args.freeze:
        freeze()
        return
    index, count = args.shard
    if not 0 <= index < count:
        parser.error("Expected 0 <= shard index < count")
    plan = json.loads((OUT / 'plan.json').read_text())
    zones = json.loads((ROOT / 'cases/v4b.json').read_text())
    config = plan['config']
    jobs = []
    for i, (case, seed) in enumerate(plan['pairs']):
        if (args.pilot and i) or i % count != index:
            continue
        for arm in plan['arms']:
            cfg = config_for(plan,arm)
            path = OUT / arm / 'mixed' / case / str(seed) / 'trace.json'
            if path.exists():
                assert json.loads(path.read_text())['config'] == cfg
            else:
                jobs.append((arm, case, seed, cfg, path))
    print('pending', len(jobs), flush=True)
    if args.dry_run or not jobs:
        return
    workers = min(len(jobs), 50)
    model = VllmPolicy(config['small'], config['context'], config['max_output'], .68, workers)
    local = LocalQueue()
    policies = dict(small=local, large=ReviewPolicy(config['large'], config['large_base_url'], config['context']))
    with ThreadPoolExecutor(workers) as pool:
        runs = [pool.submit(run, job, policies, zones) for job in jobs]
        local.serve(model, runs, config['max_output'])
        for job in runs:
            job.result()


if __name__ == '__main__':
    main()
