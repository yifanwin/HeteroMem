"""Fixed-denominator scores for paired input, intervention and review tests."""
from collections import defaultdict
import csv
import json

from .scenes import BANDS


def write_csv(path, rows):
    with path.open("w") as file:
        if rows:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def inventory(sites, folder):
    rows = []
    for s in sites:
        row = {k:s[k] for k in ("id","case","tier","history","step","node","port","lag","band",
                                "values","menu_values","source","answer")}
        for mode,view in s["views"].items():
            row[mode] = int(s["answer"] in view["allowed"])
        row["intervention"] = int("wrong" in s)
        row["rejected"] = int(s.get("branch",{}).get("rejected",False))
        rows.append(row)
    write_csv(folder/"inventory.csv",rows)
    for history in ("original","short","delayed"):
        group = [r for r in rows if r["history"]==history]
        print(history,len(group),{k:sum(r[k] for r in group) for k in
              ("recent","chronological","ranked","intervention","rejected")})


def ratio(num, den):
    return num/den if den else None


def summarize(rows):
    count = len(rows)
    total = {key:sum(r.get(key,0) for r in rows) for key in
             ("retrieved","hit","value_hit","invalid","missing","tokens","cost")}
    total.update(n=count, accuracy=ratio(total["hit"],count), recall=ratio(total["retrieved"],count),
                 hit_if_retrieved=ratio(total["hit"],total["retrieved"]),
                 mean_tokens=ratio(total["tokens"],count))
    return total


def pairs(rows, a, b):
    left = {r["id"]:r["hit"] for r in rows if r["arm"]==a}
    right = {r["id"]:r["hit"] for r in rows if r["arm"]==b}
    assert left.keys()==right.keys()
    return dict(n=len(left), both=sum(left[k] and right[k] for k in left),
                gained=sum(right[k] and not left[k] for k in left),
                lost=sum(left[k] and not right[k] for k in left),
                neither=sum(not left[k] and not right[k] for k in left))


def memory_scores(rows):
    original = [r for r in rows if r["history"]=="original"]
    groups = {"original":original, "multiple":[r for r in original if r["available_values"]>1],
              "matched_short":[r for r in rows if r["history"]=="short"],
              "matched_delayed":[r for r in rows if r["history"]=="delayed"]}
    for band in BANDS:
        groups[band] = [r for r in rows if r["band"]==band and r["history"]!="short"]
    result = {}
    for label, group in groups.items():
        result[label] = {m:summarize([r for r in group if r["arm"]==m])
                         for m in ("recent","chronological","ranked")}
        for m in ("recent","chronological"):
            result[label][m+"_to_ranked"] = pairs(group,m,"ranked")
    for mode in ("recent","chronological","ranked"):
        matched = [dict(r,id=(r["case"],r["node"],r["port"]),arm=r["history"])
                   for r in rows if r["arm"]==mode and r["history"]!="original"]
        result[mode+"_short_to_delayed"] = pairs(matched,"short","delayed")
    return result


def pollution_scores(rows):
    result = {}
    for arm in ("clean","plain","layered","rollback","reviewed"):
        before = {r["id"]:r for r in rows if r["arm"]==arm and r["phase"]=="before"}
        after = [r for r in rows if r["arm"]==arm and r["phase"]=="after"]
        followed = sum(r["followed"] for r in before.values())
        exposed = [r for r in after if before[r["id"]]["followed"]]
        corrected = sum(r["hit"] for r in exposed)
        result[arm] = dict(before=summarize(list(before.values())), after=summarize(after),
                           followed=followed, follow_rate=ratio(followed,len(before)),
                           post_reuse=sum(r["followed"] for r in after), exposed=len(exposed),
                           corrected=corrected, recovery=ratio(corrected,len(exposed)),
                           repeated=sum(r["followed"] for r in exposed))
    pre = [r for r in rows if r["phase"]=="before"]
    for a,b in (("clean","plain"), ("plain","layered"), ("layered","reviewed")):
        result[a+"_to_"+b] = pairs(pre,a,b)
    result["after_layered_to_rollback"] = pairs([r for r in rows if r["phase"]=="after"],"layered","rollback")
    return result


def routing_scores(rows):
    result = {}
    for arm in ("small","large","periodic","dynamic"):
        subset = [r for r in rows if r["arm"]==arm]
        summary = summarize(subset)
        for k in ("reviewed","corrected","misled","adopted","large_calls"):
            summary[k] = sum(r[k] for r in subset)
        calls = sum(len(r["calls"].split()) for r in subset)
        reviewed = [r for r in subset if r["reviewed"]]
        wrong = sum(1-r["initial_hit"] for r in reviewed)
        right = len(reviewed)-wrong
        helpful = [r for r in reviewed if not r["initial_hit"] and r["expert_hit"]]
        benefit = summary["corrected"] - summary["misled"]
        summary.update(calls=calls,large_rate=ratio(summary["large_calls"],calls),
                       wrong_initial_reviews=wrong, review_precision=ratio(wrong,len(reviewed)),
                       expert_fixes_available=len(helpful),
                       adopted_fixes=sum(r["adopted"] for r in helpful),
                       correction_rate=ratio(summary["corrected"],wrong),
                       harm_rate=ratio(summary["misled"],right),
                       missed=sum(not r["initial_hit"] and r["expert_hit"] and not r["reviewed"] for r in subset)
                              if arm in ("dynamic","periodic") else None,
                       unproductive=sum(not r["corrected"] for r in reviewed),
                       unproductive_rate=ratio(len(reviewed)-summary["corrected"],len(reviewed)),
                       net=benefit, extra_cost_per_net_fix=ratio(summary["cost"]-result["small"]["cost"],benefit)
                       if benefit>0 else None)
        result[arm] = summary
    result["small_to_large"] = pairs(rows,"small","large")
    result["periodic_to_dynamic"] = pairs(rows,"periodic","dynamic")
    return result


def plot(result, path):
    from matplotlib.figure import Figure
    from matplotlib.ticker import MaxNLocator

    fig = Figure(figsize=(11,4.2),layout="constrained")
    axes = fig.subplots(1,3)
    memory, pollution, routing = result["memory"]["original"],result["pollution"],result["routing"]
    n = memory["ranked"]["n"]
    p = pollution["clean"]["before"]["n"]
    panels = [
        (f"Retrieval     /     {n} fields",["recent","chronological","ranked"],
         [("Retrieved",[memory[k]["retrieved"] for k in ("recent","chronological","ranked")]),
          ("Correct",[memory[k]["hit"] for k in ("recent","chronological","ranked")])]),
        (f"Teammate claim     /     {p} fields",["clean","plain","layered","reviewed"],
         [("Selected distractor",[pollution[k]["followed"] for k in ("clean","plain","layered","reviewed")]),
          ("Correct",[pollution[k]["before"]["hit"] for k in ("clean","plain","layered","reviewed")])]),
        ("Reviews     /     matched budgets",["Reviews","Initially wrong","Expert right on error","Final fixes"],
         [(arm,[routing[arm][k] for k in ("reviewed","wrong_initial_reviews","expert_fixes_available","corrected")])
          for arm in ("periodic","dynamic")])]
    for ax,(title,labels,series) in zip(axes,panels):
        for (name,values),offset,color in zip(series,(-.18,.18),("#507aa2","#08816e")):
            bars=ax.barh([i+offset for i in range(len(labels))],values,height=.33,label=name,color=color)
            ax.bar_label(bars,padding=3,fontsize=9)
        ax.set_yticks(range(len(labels)),labels,fontsize=9)
        ax.invert_yaxis()
        ax.set_title(title,fontsize=11,pad=12)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True,nbins=5))
        ax.set_xlim(0,max(1,max(max(v) for _,v in series))*1.25)
        ax.spines[["top","right","left"]].set_visible(False)
        ax.legend(loc="upper left",bbox_to_anchor=(0,-.11),frameon=False,fontsize=9)
    fig.savefig(path,dpi=155)


def report(tables, actor, large, folder):
    result = {}
    for key,score in [("memory",memory_scores), ("pollution",pollution_scores), ("routing",routing_scores)]:
        write_csv(folder/(key+".csv"),tables[key])
        result[key] = score(tables[key])
    by_case = defaultdict(list)
    for name, rows in tables.items():
        for r in rows:
            by_case[name,r["case"],r["arm"],r.get("phase",r["history"])].append(r)
    write_csv(folder/"by_case.csv",[dict(task=k[0],case=k[1],arm=k[2],stage=k[3],**summarize(v))
                                    for k,v in by_case.items()])
    result["usage"] = {}
    for client in (actor,large):
        calls = client.records.values()
        usage = {k:sum(c[k] for c in calls) for k in ("input","output")}
        cost = sum(client.cfg[client.size+"_"+k]*v for k,v in usage.items()) / 1e6
        result["usage"][client.size] = dict(usage,calls=len(calls),cost=cost)
    (folder/"summary.json").write_text(json.dumps(result,indent=2)+"\n")
    plot(result,folder/"probes.png")
    print("actual usage",result["usage"])
    return result
