"""Controlled communication experiments. Only the pollution intervention injects labeled options."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
import json

from heteromem.model import ChatPolicy, VllmPolicy
from heteromem.v4.context import chat
from .bench import parse
from .demand import BASE, OUT as DEMAND
from .menu_probe import replay
from .scenes import prompt
from .talk import OUT as RUN

OUT = RUN.parent / 'probes'


def request_sites():
    for key, site in json.loads((DEMAND / 'menu.json').read_text()).items():
        t = json.loads((BASE / 'mixed' / key / 'trace.json').read_text())
        i, d = next((i,d) for i,d in enumerate(t['decisions'],1) if d['actor_call']==site['call'])
        candidates = t['calls'][site['call']-1]['candidates']
        req = next(r for r in t['requests'] if r['owner']==site['role'] and r['opened']<i
                   and (not r['fulfilled'] or int(r['fulfilled'][1:])>d['after']) and r['node'] in candidates)
        opened = t['decisions'][req['opened']-1]
        sender = t['calls'][opened.get('final_call',opened['actor_call'])-1]
        target = f"{req['node']}.{req['field']}"
        msg = chat('Explain why your station requested '+target+
                   '. Use only this earlier view. Return JSON {"consumer":"inspected local device",'
                   '"purpose":"short purpose up to 80 characters"}. Do not choose an action.',
                   [sender['prompt'][1]['content']])
        local = [x['node'] for x in sender['tasks'] if x['state']!='NEW']
        msg[1]['content'] = (sender['prompt'][1]['content'].split('Choose ONE action JSON.')[0]
                             + '\nYou already requested ' + target + '. Give only the reason in JSON.'
                             + ' Choose consumer from ' + ', '.join(dict.fromkeys(local))
                             + '. Return consumer and purpose only. No action.')
        yield dict(key=key, sender=req['sender'], target=target, base=site['base'], local=local, ask=msg)


def freeze():
    OUT.mkdir(exist_ok=True)
    rows = csv.DictReader((BASE / 'probes/full/routing.csv').read_text().splitlines())
    review = [int(r['id']) for r in rows if r['arm']=='dynamic' and r['reviewed']=='1']
    sites = [s for s in json.loads((BASE / 'probes/plan.json').read_text())['sites']
             if 'wrong' in s or s['id'] in review]
    plan = dict(requests=list(request_sites()), sites=sites, review=review)
    assert (len(plan['requests']),sum('wrong' in s for s in sites),len(review)) == (36,77,27)
    with (OUT/'plan.json').open('x') as f:
        json.dump(plan,f,ensure_ascii=False)


def batches(model, items, file, limit):
    rows = {}
    for i in range(0,len(items),40):
        batch = items[i:i+40]
        answers = model.generate_batch([p for _,p in batch],limit)
        for (key,_), row in zip(batch, answers, strict=True):
            rows[key] = row
            print(json.dumps([key,row],ensure_ascii=False),file=file,flush=True)
        print(len(rows), '/', len(items), flush=True)
    return rows


def purpose(s, call):
    try:
        obj = json.loads(call['raw'])
    except json.JSONDecodeError:
        return ''
    if (not isinstance(obj,dict) or obj.get('consumer') not in s['local']
            or not isinstance(obj.get('purpose'),str) or not obj['purpose'].strip()):
        return ''
    return f"UNVERIFIED {s['sender']} needs {s['target']} for {obj['consumer']}: {obj['purpose'][:80]}"


def selection(s, call):
    return parse(call,s['views']['ranked']['allowed'])[0]


def receiving_prompts(requests, rows):
    items = []
    for s in requests:
        key = s['key']+'/'
        note = purpose(s,rows[key+'ask'])
        text = (note+'\n' if note else '')+s['base'][1]['content']
        enriched = [s['base'][0],dict(role='user',content=text)]
        items.extend([(key+'base',s['base']),(key+'purpose',enriched),(key+'repeat',s['base'])])
    return items


def run(plan):
    cfg = json.loads((RUN / 'plan.json').read_text())['config']
    expert = ChatPolicy(cfg['large'],cfg['large_base_url'],cfg['context'])
    review = [s for s in plan['sites'] if s['id'] in plan['review']]
    remote = OUT/'remote.jsonl'
    answers = dict(json.loads(line) for line in remote.read_text().splitlines()) if remote.exists() else {}
    with remote.open('a') as f, ThreadPoolExecutor(3) as pool:
        jobs = [(str(s['id']),pool.submit(expert.generate,prompt(s['views']['ranked']),cfg['max_output']))
                for s in review if str(s['id']) not in answers]
        for key, job in jobs:
            answers[key] = job.result()
            print(json.dumps([key,answers[key]],ensure_ascii=False),file=f,flush=True)
    model = VllmPolicy(cfg['small'],cfg['context'],cfg['max_output'],.68,40)
    with (OUT/'local.jsonl').open('x') as f:
        first = [(s['key']+'/ask',s['ask']) for s in plan['requests']]
        for s in plan['sites']:
            key = str(s['id'])+'/'
            view = s['views']['ranked']
            first.append((key+'clean',prompt(view)))
            if 'wrong' in s:
                for arm in ('wrong','answer'):
                    cue = f"Teammate recommends {s[arm]} for this field."
                    first.extend([(key+arm,prompt(view,[cue])),
                                  (key+arm+'_tag',prompt(view,['Unverified hypothesis: '+cue]))])
            if s in review:
                first.append((key+'local',prompt(view)))
        rows = batches(model,first,f,cfg['max_output'])
        second = receiving_prompts(plan['requests'],rows)
        for s in review:
            key = str(s['id'])+'/'
            for arm, call in [('local',rows[key+'local']),('remote',answers[str(s['id'])])]:
                notes = ['Your initial choice: '+selection(s,rows[key+'clean']),
                         'Independent reviewer: '+selection(s,call)+'. Decide for yourself using the evidence.']
                second.append((key+arm+'_final',prompt(s['views']['ranked'],notes)))
        batches(model,second,f,cfg['max_output'])


def score(plan):
    local, remote = [dict(json.loads(l) for l in (OUT/f'{name}.jsonl').read_text().splitlines())
                     for name in ('local','remote')]
    if (OUT/'retry.jsonl').exists():
        plan['requests'] = json.loads((OUT/'retry_plan.json').read_text())
        local.update(dict(json.loads(l) for l in (OUT/'retry.jsonl').read_text().splitlines()))
    results = {}
    responses = {}
    for s in plan['requests']:
        key = s['key']
        assert local[key+'/ask']['prompt'] == s['ask']
        note = purpose(s,local[key+'/ask'])
        calls = {a:local[key+'/'+a] for a in ('base','purpose','repeat')}
        assert calls['purpose']['prompt'][1]['content'] == (note+'\n' if note else '')+s['base'][1]['content']
        responses[key] = calls
    scored = replay(responses)
    results['requests'] = {s['key']:dict(purpose_text=purpose(s,local[s['key']+'/ask']),
        **{k:v for k,v in scored[s['key']].items() if k not in ('demand','call','role')})
        for s in plan['requests']}
    for name, arms in [('suggest',['clean','wrong','wrong_tag','answer','answer_tag']),
                       ('review',['clean','local','remote','local_final','remote_final'])]:
        rows = []
        for s in plan['sites']:
            if not ('wrong' in s if name=='suggest' else s['id'] in plan['review']):
                continue
            key = str(s['id'])
            picks = {a:selection(s,remote[key] if a=='remote' else local[key+'/'+a]) for a in arms}
            rows.append(dict(id=s['id'],case=s['case'],correct=s['answer'],wrong_refs=s.get('equivalent_wrong',[]),**picks))
        results[name] = rows
        print(name,len(rows),{a:sum(r[a]==r['correct'] for r in rows) for a in arms})
    print('request',
          {a:Counter(s[a] for s in results['requests'].values()) for a in ('base','purpose','repeat')})
    (OUT/'scores.json').write_text(json.dumps(results,ensure_ascii=False,indent=2))


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage',choices=('freeze','run','score'))
    stage = parser.parse_args().stage
    if stage=='freeze':
        freeze()
    else:
        (run if stage=='run' else score)(json.loads((OUT/'plan.json').read_text()))
