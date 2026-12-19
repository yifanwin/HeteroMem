"""Recompute descriptive paired results from existing HeteroMem runs (repo root)."""
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import stdev

root = Path('outputs/qwen4-deepseek')
groups = ['large','small','mixed','independent']
plan = json.loads((root/'v5.6/plan.json').read_text())
keys = {(c,s) for g,c,s in plan['jobs'] if g=='mixed'}
tiers = {c:json.loads((Path('outputs/reference')/(c+'.json')).read_text())['tier'] for c,s in keys}
def load(p, name='episodes.csv'):
    with (p/name).open() as f:
        return {(r['group'],r['case'],int(r['seed'])):r for r in csv.DictReader(f)}

history = {}
for name in ('v5','v5.1','v5.2-a','v5.2-b','v5.3','v5.4','v5.5','v5.6'):
    path = root/'v5.2-controls'/name if name.startswith('v5.2-') else root/name
    r = load(path)
    oldplan=json.loads((path/'plan.json').read_text())
    sets = {}
    for g in groups+['expert']:
        games = {(c,s) for arm,c,s in r if arm==g}
        if not games:
            continue
        assert games == keys
        sets[g] = {(c,s) for c,s in keys if r[g,c,s]['won']=='1'}
    mixed = [row for (g,_,_),row in r.items() if g=='mixed']
    record={'source':str(path/'episodes.csv'), 'wins':{g:len(v) for g,v in sets.items()},
            'same_zones':oldplan.get('zones')==plan['zones'],
            'mixed_remote_cny':round(sum(float(a['cost']) for a in mixed),7),
            'mixed_calls_remote':sum(int(a['large_calls']) for a in mixed),
            'mixed_local_s':round(sum(float(a['gpu_seconds']) for a in mixed),2)}
    if set(groups) <= sets.keys():
        record['margin'] = len(sets['mixed'])-max(len(v) for g,v in sets.items() if g!='mixed')
    history[name] = record

team=load(path,'team.csv')
for row in map(json.loads,(path/'controls.jsonl').open()):
    name = row['strategy']
    sets.setdefault(name,set())
    if row['stop']=='win':
        sets[name].add((row['case'],row['seed']))
summary = {}
for g,won in sets.items():
    by_order = [sum(1 for c,s in won if s==seed) for seed in range(3)]
    summary[g]={'won':len(won),'wins_by_order':by_order,'rate_pct':round(100*len(won)/36,2),
                'sd_pp':round(stdev(by_order)*100/12,2),
                'rooms_3of3':sum(all((c,s) in won for s in range(3)) for c in tiers),
                'rooms_0of3':sum(all((c,s) not in won for s in range(3)) for c in tiers)}
rooms={c:dict(tier=tiers[c],**{g:sum((c,s) in v for s in range(3)) for g,v in sets.items()}) for c in sorted(tiers)}
comparisons={}
m=sets['mixed']
for g,v in sets.items():
    if g=='mixed':continue
    deltas=[rr['mixed']-rr[g] for rr in rooms.values()]
    comparisons[g]={'only_mixed':sorted(m-v),'only_rival':sorted(v-m),'both_win':len(m&v),'both_lose':len(keys-m-v),
                  'rooms_w_t_l':[sum(d>0 for d in deltas),deltas.count(0),sum(d<0 for d in deltas)],
                  'leave_one_room_out_margin_range':[min(sum(deltas)-d for d in deltas),max(sum(deltas)-d for d in deltas)]}
def handoff(g, cases):
    selected=[(g,c,s) for c,s in cases]
    group={k:sum(int(r[i][k]) for i in selected) for k in ['won','goal_visible','goal_obtained','ports','correct','opportunities','not_attempted','upstream_unavailable','not_retrieved','wrong_choice','withdrawn','long_opportunities','long_correct','invalid_final','reviews','changed','complete_win']}
    group.update({k:sum(int(team[i][k]) for i in selected) for k in ['covered','used','cross_disagreements']})
    return group
segments = {tier:{g:handoff(g,subset) for g in groups} for tier,subset in
            [('all',keys),('memory',{(c,s) for c,s in keys if tiers[c]=='memory'}),
             ('only_large',sets['large']-m),('only_mixed',m-sets['large'])]}
output=dict(history=history,summary=summary,rooms=rooms,paired=comparisons,segments=segments)
print(json.dumps(output,indent=2))
