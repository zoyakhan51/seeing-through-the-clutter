import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

from tangle.analysis.common import boot_ratio
from tangle.analysis.common import fmt
from tangle.analysis.common import load_swap
from tangle.analysis.common import mcnemar
from tangle.analysis.common import scene_resamples
from untangle import config
from untangle.ceiling import pick_layers
from untangle.paths import ANALYSIS

parser = argparse.ArgumentParser(description="ceiling of a one layer edit with scene bootstrap ranges and gate g1")
parser.add_argument("results",type=Path,help="the results folder of a downloaded run")
parser.add_argument("--model",default=config.MODEL)
parser.add_argument("--dataset",default=config.DATASET)
parser.add_argument("--layer",type=int,default=config.LAYER,help="the edit layer whose all squares row decides gate g1")
parser.add_argument("--sweep",action="store_true",help="read gemma's layer sweep and apply the layer rule instead of gate g1")
args = parser.parse_args()

folder = args.results/"ceiling"/args.model/args.dataset/("sweep" if args.sweep else "")
table = load_swap(folder)
key = ["scene_id","image_id","version","split"]
correct = table.pivot_table(index=key,columns="condition",values="exact_match",aggfunc="first").reset_index()
logprob = table.pivot_table(index=key,columns="condition",values="logprob",aggfunc="first").reset_index()
wide = correct.merge(logprob,on=key,suffixes=("","_lp"))
names = [c for c in table["condition"].unique() if c not in ["clean","cluttered"]]
versions = list(table["version"].unique())
gate_row = f"cut{args.layer}_all"
groups = [("all scenes",wide),("outside validation",wide[wide["split"]!="validation"]),
          ("test split",wide[wide["split"]=="test"]),("validation",wide[wide["split"]=="validation"])]

lines = [f"# Ceiling of a one-layer edit: {args.model} on {args.dataset}","",
         f"{len(wide)} cluttered images from {wide['scene_id'].nunique()} scenes. Each row gives clean notes at one decoder layer only: "
         "`_U` to the untouched squares (Part 1's cut rows), `_all` to all 256 image tokens. Ranges: 95%, bootstrap over scenes. "
         "Share = (row − A) / (D − A).",""]
rows = []
gate = None
for group_name,group in groups:
    if len(group)==0:
        continue
    scenes = np.sort(group["scene_id"].unique())
    draws = scene_resamples(scenes)
    lines += [f"## {group_name} ({len(scenes)} scenes)",""]
    for version in ["pooled"]+versions:
        c = group if version=="pooled" else group[group["version"]==version]
        index = np.searchsorted(scenes,c["scene_id"].to_numpy())
        # summing a per image quantity within each scene so the resamples draw whole scenes
        per_scene = lambda values:np.bincount(index,weights=np.asarray(values,dtype=float),minlength=len(scenes))
        n = per_scene(np.ones(len(c)))
        a = c["A"].astype(float).to_numpy()
        d = c["D"].astype(float).to_numpy()
        lines += [f"### {version}","","| run | accuracy % | minus A (points) | McNemar p | log p minus A (nats) | share of D − A % |","|---|---|---|---|---|---|"]
        for name in names:
            x = c[name].astype(float).to_numpy()
            acc = boot_ratio(per_scene(x),n,draws)
            diff = boot_ratio(per_scene(x-a),n,draws)
            lp = boot_ratio(per_scene(c[name+"_lp"].to_numpy()-c["A_lp"].to_numpy()),n,draws)
            p = mcnemar(int(((x==1)&(a==0)).sum()),int(((x==0)&(a==1)).sum()))
            share = boot_ratio(per_scene(x-a),per_scene(d-a),draws) if (d-a).sum()>0 else (np.nan,np.nan,np.nan)
            lines.append(f"| {name} | {fmt(*acc)} | {fmt(*diff)} | {p:.2g} | {fmt(*lp,scale=1,digits=2)} | {fmt(*share)} |")
            rows.append({"group":group_name,"version":version,"run":name,"images":len(c),"accuracy":acc[0],"accuracy_low":acc[1],"accuracy_high":acc[2],
                         "minus_A":diff[0],"minus_A_low":diff[1],"minus_A_high":diff[2],"mcnemar_p":p,
                         "logp_minus_A":lp[0],"logp_low":lp[1],"logp_high":lp[2],"share":share[0],"share_low":share[1],"share_high":share[2]})
            if group_name=="validation" and version=="pooled" and name==gate_row:
                gate = {"diff":diff,"lp":lp}
        lines.append("")

if args.sweep:
    # the rule reads the pooled share of D - A of each sweep layer's all squares row on the validation scenes
    shares = {}
    for r in rows:
        found = re.match(r"^cut(\d+)_all$",r["run"])
        if r["group"]=="validation" and r["version"]=="pooled" and found and int(found.group(1)) in config.LAYER_SWEEP:
            shares[int(found.group(1))] = r["share"]
    layers = sorted(shares)
    layer,alt,reached = pick_layers(shares,layers,config.LAYER_SHARE)
    head = ["## Layer rule (fixed in RULES.md section 12 before the sweep)","",
            "| layer | share of D − A % |","|---|---|"]+[f"| {l} | {100*shares[l]:.1f} |" for l in layers]+["",
            f"Edit layer **{layer}**, second choice **{alt}** "+
            (f"(the latest layer at or above {100*config.LAYER_SHARE:.0f}%)." if reached else f"(no layer reached {100*config.LAYER_SHARE:.0f}%, so the largest share)."),
            f"Write `\"{args.model}\":({layer},{alt})` into `LAYERS` in `src/untangle/config.py` before any later stage.",""]
    verdict = f"layers {layer} and {alt}"
    lines = lines[:4]+head+lines[4:]
    name = f"ceiling_sweep_{args.model}_{args.dataset}"
else:
    head = ["## Gate G1 (fixed in RULES.md before any data)",""]
    name = f"ceiling_{args.model}_{args.dataset}"
if args.sweep:
    # the sweep has no gate: gate g1 is read from the full ceiling at the chosen layer
    pass
elif gate is None:
    head += [f"No `{gate_row}` row on validation scenes, so the gate cannot be read from this run.",""]
    verdict = "not read"
else:
    passed = gate["diff"][0]>0 and gate["lp"][1]>0
    verdict = "pass" if passed else "fail"
    head += [f"`{gate_row}` against A on the validation scenes: accuracy {fmt(*gate['diff'])} points (point estimate must be above 0), "
             f"log p {fmt(*gate['lp'],scale=1,digits=2)} nats (range must be above 0) -> **{verdict}**",""]
if not args.sweep:
    lines = lines[:4]+head+lines[4:]

out = ANALYSIS/"stats"
out.mkdir(parents=True,exist_ok=True)
(out/f"{name}.md").write_text("\n".join(lines)+"\n",encoding="utf-8",newline="\n")
pd.DataFrame(rows).to_csv(out/f"{name}.csv",index=False,lineterminator="\n")
print(f"{name}: {len(wide)} images, {'layer rule' if args.sweep else 'gate g1'} {verdict}")
