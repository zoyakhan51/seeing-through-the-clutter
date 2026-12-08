import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from tangle import config as part1
from tangle import records
from tangle.analysis.common import load_swap
from untangle import config
from untangle.paths import ANALYSIS
from untangle.split import folds

parser = argparse.ArgumentParser(description="health report of one downloaded part 2 run")
parser.add_argument("results",type=Path,help="the results folder of a downloaded run")
parser.add_argument("--part1",type=Path,default=None,help="the results folder of the part 1 full run to compare with")
parser.add_argument("--ceiling",type=Path,default=None,help="the results folder of the part 2 ceiling run to compare the oracle with")
parser.add_argument("--name",default=None,help="name of the report file")
args = parser.parse_args()

lines = [f"# Part 2 run checks: {args.results}",""]
environment = json.loads((args.results/"environment.json").read_text(encoding="utf-8"))
manifest = json.loads((args.results/"manifest.json").read_text(encoding="utf-8"))
lines += [f"- mode {environment['mode']}, commit {environment['commit'][:10]}, gpus {environment['gpus']}",f"- packages: {environment['packages']}",""]
lines += ["| step | exit codes | minutes | chunks |","|---|---|---|---|"]
for step in manifest["steps"]:
    lines.append(f"| {step['step']} | {step.get('exit_codes',step.get('skipped'))} | {step.get('minutes','')} | {step.get('chunks','')} |")
lines.append("")
verdicts = []

# gemma's layer sweep leaves its chunks in a sweep folder next to the ceiling's own chunks
ceilings = [(base,f) for base in sorted((args.results/"ceiling").glob("*/*")) for f in [base,base/"sweep"] if any(f.glob("chunk_*.csv"))]
kv_row = f"cut{config.KV_CHECK_LAYER}_all"
for base,folder in ceilings:
    table = load_swap(folder)
    answers = table.pivot_table(index="image_id",columns="condition",values="answer",aggfunc="first")
    logprob = table.pivot_table(index="image_id",columns="condition",values="logprob",aggfunc="first")
    plain = table[table["condition"].isin(["clean","cluttered"])]
    a_gap = table.loc[table["condition"]=="A","check_diff"].max()
    d_gap = table.loc[table["condition"]=="D","check_diff"].max()
    same_a = (answers["A"]==answers["cluttered"]).mean()
    same_d = (answers["D"]==answers["clean"]).mean()
    parsed = table["parsed"].mean()
    nonfinite = int((~np.isfinite(table["logprob"])).sum())
    title = f"{base.parent.name} {base.name}"+(" layer sweep" if folder!=base else "")
    lines += [f"## Ceiling {title}: {table['image_id'].nunique()} cluttered images",
              f"- largest logit gap A vs plain cluttered (must be 0): {a_gap}",
              f"- largest logit gap D vs plain clean (must be 0): {d_gap}",
              f"- A answers equal plain cluttered answers: {same_a:.2%}",
              f"- D answers equal plain clean answers: {same_d:.2%}",
              f"- parsed answers: {parsed:.2%}",
              f"- non finite log probabilities (must be 0): {nonfinite}",
              f"- answers that hit the {part1.MAX_NEW_TOKENS} token cap: {int((table['new_tokens']>=part1.MAX_NEW_TOKENS).sum())}",
              f"- greedy path equals gold agrees with the scorer (plain rows): {(plain['greedy_gold']==plain['exact_match']).mean():.2%}",""]
    verdicts += [("A equals plain cluttered",a_gap==0 and same_a==1),("D equals plain clean",d_gap==0 and same_d==1),
                 ("every answer parsed",parsed==1),("no non finite values",nonfinite==0)]
    if kv_row in answers.columns:
        # gemma's later layers reuse the keys and values of earlier ones so clean notes entering them cannot reach the question
        kv_gap = table.loc[table["condition"]==kv_row,"check_diff"].max()
        same_kv = (answers[kv_row]==answers["cluttered"]).mean()
        # the logit gap is measured against the plain cluttered row of the same batch, which is what rule 12.1 judges
        # the answers are compared with the plain rows of the first batch, whose size differs, so rounding can tip a near tie
        lines += [f"- largest logit gap {kv_row} vs plain cluttered in its own batch (must be 0, shared keys and values): {kv_gap}",
                  f"- {kv_row} answers equal the first batch's plain cluttered answers (reported only, batches of different size): {same_kv:.2%}",""]
        verdicts += [(f"{kv_row} logits equal plain cluttered",kv_gap==0)]
    lines += ["| version | images | clean % | cluttered % |","|---|---|---|---|"]
    for version,group in table[table["condition"]=="cluttered"].groupby("version",sort=False):
        clean = table[(table["condition"]=="clean")&(table["version"]==version)]
        lines.append(f"| {version} | {len(group)} | {100*clean['exact_match'].mean():.1f} | {100*group['exact_match'].mean():.1f} |")
    lines.append("")

    if args.part1 is not None:
        old = load_swap(args.part1/"swap"/base.parent.name/base.name)
        old = old[old["image_id"].isin(answers.index)]
        old_answers = old.pivot_table(index="image_id",columns="condition",values="answer",aggfunc="first").loc[answers.index]
        old_logprob = old.pivot_table(index="image_id",columns="condition",values="logprob",aggfunc="first").loc[answers.index]
        agree_clean = (answers["clean"]==old_answers["clean"]).mean()
        agree_cluttered = (answers["cluttered"]==old_answers["cluttered"]).mean()
        lines += ["### Against the part 1 full run (same images)",
                  f"- plain clean answers equal part 1: {agree_clean:.2%}",
                  f"- plain cluttered answers equal part 1: {agree_cluttered:.2%}"]
        verdicts += [("plain answers match part 1 on at least 99% of images",min(agree_clean,agree_cluttered)>=0.99)]
        # part 1 has cut rows only where it ran its long swap rows (qwen 4b) and only the ceiling has the untouched rows
        for layer in [l for l in config.CEILING_LAYERS if f"cut_{l}" in old_logprob.columns and f"cut{l}_U" in logprob.columns]:
            ours = float((logprob[f"cut{layer}_U"]-logprob["A"]).mean())
            theirs = float((old_logprob[f"cut_{layer}"]-old_logprob["A"]).mean())
            largest = float((logprob[f"cut{layer}_U"]-old_logprob[f"cut_{layer}"]).abs().max())
            lines.append(f"- cut{layer}_U log p gain over A {ours:.3f} nats against part 1's cut_{layer} {theirs:.3f} (largest per image difference {largest:.4f})")
            verdicts += [(f"cut{layer}_U gain within 0.05 nats of part 1",abs(ours-theirs)<=0.05)]
        lines.append("")

for folder in sorted((args.results/"acts_check").glob("*/*")):
    files = sorted(folder.glob("chunk_*.npz"))
    parts = [dict(np.load(f)) for f in files]
    dup = max(float(p["dup_diff"].max()) for p in parts)
    nonfinite = sum(int(p["nonfinite"].sum()) for p in parts)
    scenes = sum(len(p["scene_id"]) for p in parts)
    lines += [f"## Activations {folder.parent.name} {folder.name}: {scenes} scenes in {len(files)} chunk files",
              f"- largest difference between two passes of the same clean picture (must be 0): {dup}",
              f"- non finite values at the edit layers (must be 0): {nonfinite}"]
    verdicts += [("two passes of the same clean picture are identical",dup==0),("no non finite activations",nonfinite==0)]
    if args.part1 is not None:
        ids = np.concatenate([p["check_image_id"] for p in parts])
        ours_clean = np.concatenate([p["bg_clean"] for p in parts])
        ours_clut = np.concatenate([p["bg_clut"] for p in parts])
        old = np.load(args.part1/"notes"/folder.parent.name/folder.name/"chunk_000.npz")
        at = list(old["llm_layers"]).index(config.CHECK_LAYER)
        where = {str(i):n for n,i in enumerate(old["image_id"])}
        pick = [where[str(i)] for i in ids]
        gap = max(float(np.abs(ours_clean.astype(np.float32)-old["bg_llm_clean"][pick,at].astype(np.float32)).max()),
                  float(np.abs(ours_clut.astype(np.float32)-old["bg_llm_clut"][pick,at].astype(np.float32)).max()))
        lines.append(f"- background means at layer {config.CHECK_LAYER} against part 1's notes, {len(ids)} cluttered pictures: largest difference {gap} (must be 0)")
        verdicts += [(f"layer {config.CHECK_LAYER} means equal part 1's notes",gap==0 and len(ids)>0)]
    lines.append("")

for fit in sorted((args.results/"editors").glob("*/*/layer*/summary.json")):
    summary = json.loads(fit.read_text(encoding="utf-8"))
    lines += [f"## Editors fitted at layer {summary['layer']} on {summary['train_scenes']} training scenes ({summary['train_pairs']:,} pairs)"]
    for family,chosen in summary["chosen"].items():
        lines.append(f"- {family}: {chosen['setting']}, validation leak loss {chosen['val_leak_loss']:.4f}, mean edit on clean tokens {chosen['clean_edit']:.4g} ({'quiet' if chosen['quiet'] else 'not quiet: no setting was quiet so the quietest was taken'})")
    lines.append("")

for layer_folder in sorted((args.results/"editors").glob("*/*/layer*")):
    fits = sorted(layer_folder.glob("sae_*.json"))
    if not fits:
        continue
    lines.append(f"## Autoencoders {layer_folder.parent.parent.name} {layer_folder.parent.name} {layer_folder.name}")
    for fit in fits:
        s = json.loads(fit.read_text(encoding="utf-8"))
        # a share of the leak explained has no value for a square type with no leak
        numbers = [v for k,v in s.items() if isinstance(v,float) and not k.startswith("leak_explained")]
        line = f"- {s['name']}: {s['epochs']} epochs on {s['train_pairs']:,} pairs, validation score {s['val_score']:.4f}, dead task slots {s['dead_task']:.1%}"
        if s["setting"]["clutter"]:
            line += (f", mean edit on clean tokens {s['clean_edit']:.4g} (quiet below {s['quiet_limit']:.4g}), dead clutter slots {s['dead_clutter']:.1%}, "
                     f"clean tokens with a clutter slot active {s['clutter_active_clean']:.1%}")
        lines.append(line)
        verdicts += [(f"the validation numbers of {s['name']} at {layer_folder.name} are finite",all(np.isfinite(numbers)))]
    if (layer_folder/"choice.json").exists():
        c = json.loads((layer_folder/"choice.json").read_text(encoding="utf-8"))
        lines.append(f"- chosen: partitioned {c['partitioned']} ({'quiet' if c['partitioned_quiet'] else 'not quiet'}), plain {c['plain']}, candidate clutter slots per layer {c['candidates']}")
    lines.append("")

for root in sorted((args.results/"editors").glob("*/*/crossfit")):
    fold_of = folds()
    jobs = {}
    for path in sorted(root.glob("fold*/*.json")):
        s = json.loads(path.read_text(encoding="utf-8"))
        jobs[(s["fold"],s["family"])] = s
    lines.append(f"## Cross fit {root.parent.parent.name} {root.parent.name}: {len(jobs)} of {len(config.CROSSFIT_JOBS)} jobs")
    hygiene = True
    finite = True
    for (fold,family),s in sorted(jobs.items()):
        train = set(s["train_scenes"])
        tested = set(s["test_scenes"])
        # a fold trains on the other folds only and edits its own scenes only
        hygiene = hygiene and not train&tested and all(fold_of[x] not in ("val",fold) for x in train) and all(fold_of[x]==fold for x in tested)
        hygiene = hygiene and all(fold_of[x]=="val" for x in s["val_scenes"])
        line = f"- fold {fold} {family}: {len(train)} training scenes ({s['train_pairs']:,} pairs), {len(tested)} test scenes, {s['minutes']} min"
        if family=="partitioned":
            line += (f", {s['epochs']} epochs, mean edit on clean validation tokens at alpha {config.FROZEN['alpha']:g} {s['clean_edit_alpha']:.4g} "
                     f"(quiet below {s['quiet_limit']:.4g}), clean tokens with a clutter slot active {s['clutter_active_clean']:.1%}, dead task slots {s['dead_task']:.1%}")
        elif family=="plain":
            line += f", {s['epochs']} epochs, validation rebuild error {s['val_score']:.4f}, mean edit on clean validation tokens {s['clean_edit_alpha']:.4g}"
        else:
            line += ", validation leak loss "+", ".join(f"{n} {s[n+'_val_leak_loss']:.4f}" for n in ["lin_a","lin_b","mlp"])
        lines.append(line)
        numbers = [v for k,v in s.items() if isinstance(v,float) and not k.startswith("leak_explained")]
        finite = finite and all(np.isfinite(numbers))
    parts = [s for (fold,family),s in jobs.items() if family=="partitioned"]
    verdicts += [("every job of the cross fit finished",len(jobs)==len(config.CROSSFIT_JOBS)),
                 ("no editor was trained on a scene it edits or on a validation scene",hygiene),
                 ("every fold's autoencoder is quiet on clean tokens at the chosen alpha before the test",bool(parts) and all(s["quiet"] for s in parts)),
                 ("every number of the cross fit is finite",finite)]
    lines.append("")

for folder in sorted((args.results/"mechanism").glob("*/*")):
    parts = [np.load(f) for f in sorted(folder.glob("chunk_*.npz"))]
    pictures = sum(len(p["image_id"]) for p in parts)
    # a square type a picture does not have is nan so only the types it has must be finite
    finite = all(bool(np.isfinite(p[n][p["count"]>0]).all()) for p in parts for n in p.files if n=="base" or n.startswith("left"))
    finite = finite and all(bool(np.isfinite(p[n]).all()) for p in parts for n in p.files if n.startswith(("change","clean_active","clean_l1","clean_edit")))
    lines += [f"## Mechanism {folder.parent.name} {folder.name}: {pictures} cluttered and {sum(len(p['clean_image_id']) for p in parts)} clean pictures",
              f"- every leak and clean activity value is finite: {finite}",""]
    verdicts += [("every mechanism value is finite",finite)]

for folder in sorted((args.results/"rank").glob("*/*")):
    parts = [np.load(f) for f in sorted((folder/"attrib").glob("chunk_*.npz"))]
    parts = [p for p in parts if len(p["image_id"])]
    if parts:
        nonfinite = sum(int(p["nonfinite"].sum()) for p in parts)
        gains = all(bool(np.isfinite(p[name]).all()) for p in parts for name in p.files if name.startswith("gain"))
        lines += [f"## Ranking {folder.parent.name} {folder.name}",
                  f"- attribution on {sum(len(p['image_id']) for p in parts)} pictures, gradients not finite even unscaled (must be 0): {nonfinite}"]
        verdicts += [("every attribution gradient and gain is finite",nonfinite==0 and gains)]
    ablate = [pd.DataFrame(records.read_csv(f)) for f in sorted((folder/"ablate").glob("chunk_*.csv")) if f.stat().st_size>0]
    if ablate:
        ablate = pd.concat(ablate,ignore_index=True)
        finite = bool(np.isfinite(pd.to_numeric(ablate["logprob_gain"])).all())
        lines += [f"- direct ablation of the top {config.RANK_CHECK} slots per layer: {len(ablate)} rows, all log probabilities finite: {finite}"]
        verdicts += [("every direct ablation log probability is finite",finite)]
    lines.append("")

for folder in sorted(f for f in (args.results/"eval").glob("*/*/*") if f.is_dir()):
    table = load_swap(folder)
    nothing = table[table["condition"]=="nothing"]
    answers = table.pivot_table(index="image_id",columns="condition",values="answer",aggfunc="first")
    plain = answers["clean"].where(answers.index.str.endswith("_clean"),answers.get("cluttered"))
    gap = nothing["check_diff"].max()
    same = (answers["nothing"]==plain).mean()
    parsed = table["parsed"].mean()
    hook = pd.to_numeric(table["hook_gap"],errors="coerce")
    offline = pd.to_numeric(table["offline_gap"],errors="coerce")
    inputs = pd.to_numeric(table["input_gap"],errors="coerce")
    lines += [f"## Evaluation {folder.name} on {folder.parent.parent.name} {folder.parent.name}: {table['image_id'].nunique()} pictures",
              f"- largest logit gap of the nothing row against its plain row (must be 0): {gap}",
              f"- nothing answers equal the plain answers: {same:.2%}",
              f"- parsed answers: {parsed:.2%}",
              f"- edit inside the model against the editor run outside it on the same notes, {int(hook.notna().sum())} rows: largest difference {hook.max():.2e} (must be 0)",
              f"- saved notes against the notes inside the batch: largest difference {inputs.max():.2e}, median {inputs.median():.2e} (reported)",
              f"- edit from the saved notes against the edit inside the model: largest difference {offline.max():.2e} (reported)",
              "- every difference is a share of the size of the notes"]
    verdicts += [("nothing removed equals the plain row",gap==0 and same==1),("every answer parsed",parsed==1),
                 ("the edit inside the model is the editor's own output",hook.notna().any() and hook.max()==0)]
    if folder.name=="test":
        fold_of = folds()
        recorded = {int(x) for f in sorted((args.results/"acts_check"/folder.parent.parent.name/folder.parent.name).glob("chunk_*.npz")) for x in np.load(f)["scene_id"]}
        expected = {x for x in recorded if fold_of[x]!="val"}
        once = bool((table.groupby(["image_id","condition"]).size()==1).all())
        right_fold = bool((table["fold"].astype(str)==table["scene_id"].map(fold_of).astype(str)).all())
        covered = set(table["scene_id"])==expected
        lines.append(f"- the test edits {table['scene_id'].nunique()} of the {len(expected)} recorded scenes outside validation, every picture and row once: {once}, every row with its scene's fold: {right_fold}")
        verdicts += [("the test edits every scene outside validation once with its own fold's editors",once and right_fold and covered)]
    if args.part1 is not None and "cluttered" in answers.columns:
        old = load_swap(args.part1/"swap"/folder.parent.parent.name/folder.parent.name)
        old_answers = old.pivot_table(index="image_id",columns="condition",values="answer",aggfunc="first")
        shared = answers.index.intersection(old_answers.index)
        agree_clean = (answers.loc[shared,"clean"]==old_answers.loc[shared,"clean"]).mean()
        agree_cluttered = (answers.loc[shared,"cluttered"]==old_answers.loc[shared,"cluttered"]).mean()
        lines.append(f"- plain answers against the part 1 full run on {len(shared)} cluttered pictures: clean {agree_clean:.2%}, cluttered {agree_cluttered:.2%}")
        verdicts += [("plain answers of the evaluation match part 1 on at least 99% of images",len(shared)>0 and min(agree_clean,agree_cluttered)>=0.99)]
    oracles = [name for name in answers.columns if re.fullmatch(r"oracle\d*",name)]
    if args.ceiling is not None and oracles:
        ceiling = load_swap(args.ceiling/"ceiling"/folder.parent.parent.name/folder.parent.name)
        for name in oracles:
            # an oracle row without a number edits the stage's layer
            layer = int(name[len("oracle"):] or config.LAYER)
            top = ceiling[ceiling["condition"]==f"cut{layer}_all"].set_index("image_id")
            oracle = answers[name].dropna()
            agree = (oracle==top.loc[oracle.index,"answer"]).mean()
            oracle_logprob = table[table["condition"]==name].set_index("image_id")["logprob"]
            largest = float((oracle_logprob-top.loc[oracle_logprob.index,"logprob"]).abs().max())
            lines += [f"- {name} answers equal the ceiling run's cut{layer}_all answers: {agree:.2%} of {len(oracle)} pictures",
                      f"- {name} log p of the right answer against the ceiling run's cut{layer}_all: largest difference {largest} (must be 0)"]
            verdicts += [(f"{name} matches the ceiling row on at least 99% of pictures",agree>=0.99),
                         (f"the hook acts at layer {layer} on the image tokens: {name} log p equals the ceiling row exactly",largest==0)]
    lines.append("")

lines += ["## Verdict",""]+[f"- {'PASS' if ok else 'FAIL'}: {what}" for what,ok in verdicts]
lines += ["",f"**{'All checks pass.' if all(ok for _,ok in verdicts) else 'At least one check failed: read no result.'}**",""]
out = ANALYSIS/"checks"
out.mkdir(parents=True,exist_ok=True)
name = args.name or args.results.parent.name
(out/f"{name}.md").write_text("\n".join(lines)+"\n",encoding="utf-8",newline="\n")
print("\n".join(lines))
