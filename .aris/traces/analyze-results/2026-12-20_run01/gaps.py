"""Group first-use and eventual cross-station handoffs. Uses references only offline."""
import csv,json
from collections import Counter
from pathlib import Path
p=Path("outputs/qwen4-deepseek/v5.6")
hands=json.loads((p/'handoffs.json').read_text())
rows={(r['group'],r['case'],r['seed']):r for r in csv.DictReader((p/'episodes.csv').open())}
team={(r['group'],r['case'],r['seed']):r for r in csv.DictReader((p/'team.csv').open())}
out={}
for g in ['mixed','large','small','independent']:
    agg=Counter()
    detail={}
    for (group,c,s),row in rows.items():
        if group!=g:continue
        ref=json.loads(Path('outputs/reference',c+'.json').read_text())
        if ref['tier']!='memory':continue
        t=json.loads((p/group/c/s/'trace.json').read_text())
        entries=hands['/'.join((group,c,s))]
        targets={(a['node'],k):v for a in ref['actions'] for k,v in a['args'].items()}
        reviews=[d["after"] for d in t['decisions'] if d['review']]
        q=Counter()
        for h in entries:
            src,field=h['source'].split('.',1)
            val=targets[tuple(h['target'].split('.',1))]
            e=next((int(event['id'][1:]) for event in t['events']
                    if event['node']==src and event['id']+'.'+field in event['published']
                    and (event['result'].get('output_values') or event['result'].get('content') or {}).get(field)==val),None)
            stage='never_produced' if not e else 'used' if h['eventual'] else 'produced_unused'
            q[stage]+=1
            q[h['outcome']+'_'+stage]+=1
            if h['outcome']=='upstream_unavailable':
                first=int(h['event'][1:])
                if reviews and first<=reviews[0]:q['early_unavailable']+=1
                if reviews and first>reviews[-1]+1:q['late_unavailable']+=1
            if reviews and not h['eventual']:
                if e and e>reviews[-1]:q['unused_source_after_last_review']+=1
                if h.get('event') and int(h['event'][1:])>reviews[-1]+1:q['miss_first_after_last_review']+=1
        assert q['used']==int(team[g,c,s]['used'])
        assert q['produced_unused']+q['used']==int(team[g,c,s]['covered'])
        q['wins']=int(row['won'])
        agg.update(q)
        detail[c+'/'+s]={'counts':dict(q),'review_after_steps':reviews,'steps':int(row['steps'])}
    out[g]={'total':dict(agg),'pairs':detail}
print(json.dumps(out,indent=2))
