"""Offline candidate coverage and V5.5 opening check. Run from HeteroMem root."""
import json
import re
from pathlib import Path
from collections import Counter,defaultdict
from heteromem.v4.metrics import action_grade, outputs
root=Path('outputs/qwen4-deepseek')
d=root/'v5.6'
coverage=defaultdict(Counter)
details=[]
for f in sorted((d/'mixed').glob('*/*/trace.json')):
    t=json.loads(f.read_text())
    ref=json.loads((Path('outputs/reference')/(t['case']+'.json')).read_text())
    facts={f'P{i}':('public',str(i),v) for i,v in enumerate(t['public'])}
    for e in t['events']:
        for r in e['published']:
            field=r.split('.',1)[1]
            facts[r]=(e['node'],field,outputs(e)[field])
    for decision in t['decisions']:
        if not decision['review']: continue
        actor,review=[t['calls'][decision[i]-1] for i in ('actor_call','expert_call')]
        choices=actor['prompt'][1]['content'].rsplit('Current choices (numbers change each turn):',1)[1]
        grades,actions={},{}
        for i,op,node,args in re.findall(r'^(\d+)\. (tool_call|use_item) (\S+) (\{.*\})$',choices,re.M):
            a=dict(action=op,node_id=node,arguments=json.loads(args))
            assert set(a['arguments'].values())<=set(actor['retrieved'])
            grades[int(i)]=action_grade(a,facts,ref,t['goal'])
            actions[int(i)]=a
        pair=[grades[i] for i in decision['review_choices']]
        selected=decision.get('chosen')
        outside=bool(selected and not any(
            all(selected[k]==v for k,v in actions[i].items()) for i in decision['review_choices']))
        if True in pair: category='pair_match'
        elif True in grades.values(): category='only_elsewhere_in_menu'
        else: category='no_menu_match'
        before,suggested,final=[action_grade(a,facts,ref,t['goal']) for a in
                                 (actor['action'],review['action'],decision.get('chosen'))]
        for name in ['all',ref['tier'],decision['trigger']]:
            c=coverage[name]
            c[category]+=1
            c['pair_both_comparable']+=None not in pair
            c['pair_both_comparable_neither_matches']+=pair==[False,False]
            c['proposal_matches']+=before is True
            c['suggestion_matches']+=suggested is True
            c['final_matches']+=final is True
            c['final_match_when_pair_has_no_match']+=final is True and True not in pair
            c['final_action_outside_pair']+=outside
        details.append([t['case'],t['seed'],decision['actor_call'],decision['trigger'],pair,category,before,suggested,final,outside])
assert len(details)==133
old=root/'v5.5'
prefix={}
for f in sorted((old/'mixed').glob('*/*/trace.json')):
    a=json.loads(f.read_text())
    b=json.loads((old/'independent'/f.relative_to(old/'mixed')).read_text())
    n=0
    for i,(x,y) in enumerate(zip(a['calls'],b['calls']),1):
        if x['role']=='leader': break
        assert x['prompt']==y['prompt']
        if x.get('action')!=y.get('action') or x.get('error')!=y.get('error'):
            n=i
            break
    prefix[f"{a['case']}/{a['seed']}"]=n or None
models={}
for batch in ('v5.5','v5.6'):
    for g in ['large','mixed']:
        models[batch+'/'+g]=Counter(call.get('resolved_model') for f in (root/batch/g).glob('*/*/trace.json')
                                   for call in json.loads(f.read_text())['calls'] if call.get('backend')=='api')
print(json.dumps(dict(coverage=coverage,old_first_difference=prefix,remote_identity=models,
                      columns=['case','seed','actor_call','trigger','pair_grades','coverage','proposal','review','final','outside_pair'],
                      reviews=details),indent=2))
