import argparse
import time

from tangle import config as part1
from tangle import data
from tangle import hooks
from tangle import model as qwen
from tangle import records
from tangle import work
from untangle import config
from untangle import rows
from untangle.hooks import Ceiling
from untangle.paths import CEILING

parser = argparse.ArgumentParser(description="answer every cluttered picture with clean notes at one decoder layer only")
parser.add_argument("dataset",choices=list(part1.DATASETS))
parser.add_argument("--model",default=config.MODEL,choices=list(part1.MODELS))
parser.add_argument("--worker",type=int,default=0)
parser.add_argument("--workers",type=int,default=1)
parser.add_argument("--sweep",action="store_true",help="gemma's layer sweep on the validation scenes instead of the ceiling at the chosen layers")


def ceiling_plans(layers):
    """Name the ceiling rows and give each one its swap plan"""
    plans = {"A":part1.SWAP["A"],"D":part1.SWAP["D"]}
    for layer in layers:
        # the untouched row is part 1's cut row and the all row also gives the clutter squares their clean notes
        plans[f"cut{layer}_U"] = {"when":layer,"object":0,"background":0,"clutter":1}
        plans[f"cut{layer}_all"] = {"when":layer,"object":0,"background":0,"clutter":0}
    return plans


def all_plan(layer,side=None):
    """Clean notes on all 256 image tokens at one layer, with the clean per layer input from that layer on if side is after"""
    plan = {"when":layer,"object":0,"background":0,"clutter":0}
    if side:
        plan["side"] = side
    return plan


def gemma_batches(sweep):
    """The batches of gemma's ceiling as lists of row names with their plans

    The first batch keeps the eight rows of qwen's ceiling batch so the test's oracle row can be matched exactly.
    The second batch holds the rows qwen does not need: the per layer input from the cut on, and the check that
    clean notes entering the first layer that reuses keys and values leave the answer exactly as cluttered.
    """
    kv = config.KV_CHECK_LAYER
    if sweep:
        layers = config.LAYER_SWEEP
        first = {"A":part1.SWAP["A"],"D":part1.SWAP["D"],**{f"cut{l}_all":all_plan(l) for l in layers[:4]}}
        second = {**{f"cut{l}_all":all_plan(l) for l in layers[4:]},f"cut{kv}_all":all_plan(kv)}
        return [first,second]
    first = ceiling_plans(config.CEILING_LAYERS)
    second = {**{f"cut{l}_all_side":all_plan(l,"after") for l in config.CEILING_LAYERS},f"cut{kv}_all":all_plan(kv)}
    return [first,second]


def pick_layers(shares,layers,cutoff):
    """The layer rule of RULES section 12: the latest layer closing at least the cutoff share and the next layer after it

    shares maps each sweep layer to its pooled share of D - A on validation. If no layer reaches the cutoff the
    layer with the largest share is taken. The second choice is the next sweep layer after the edit layer, or the
    one before it when the edit layer is the last.
    """
    reached = [l for l in layers if shares[l]>=cutoff]
    layer = max(reached) if reached else max(layers,key=lambda l:shares[l])
    later = [l for l in layers if l>layer]
    alt = min(later) if later else max(l for l in layers if l<layer)
    return layer,alt,bool(reached)


if __name__=="__main__":
    args = parser.parse_args()
    model,processor = qwen.load(args.model)
    family = qwen.family_of(model)
    assert family=="gemma" or not args.sweep,"the layer sweep is gemma's stage 1a"
    # qwen's ceiling is the finished stage 1 so its single batch of eight rows and part 1's surgery stay as they were
    batches = gemma_batches(args.sweep) if family=="gemma" else [ceiling_plans(config.CEILING_LAYERS)]
    kv_row = f"cut{config.KV_CHECK_LAYER}_all"
    prefill = part1.DATASETS[args.dataset]["prefill"]
    end_id = qwen.end_token(model,processor)
    folder = CEILING/args.model/args.dataset/("sweep" if args.sweep else "")
    chunks,total = work.my_chunks(args.dataset,args.worker,args.workers)
    started = time.time()
    done = 0
    for k,chunk in chunks:
        out = folder/f"chunk_{k:03d}.csv"
        if out.exists():
            continue
        if work.past_deadline():
            print(f"ceiling {args.model} {args.dataset}: stopping at the deadline before chunk {k}")
            break
        results = []
        for scene in chunk:
            # the sweep chooses the layer so it runs on the validation scenes only
            if args.sweep and scene["split"]!="validation":
                continue
            clean_row = scene["rows"][0]
            clean = data.load_image(args.dataset,clean_row)
            prompt = qwen.prompt_text(processor,clean_row["question"],prefill)
            for v,row in enumerate(scene["rows"][1:]):
                image = data.load_image(args.dataset,row)
                m = data.masks(clean,image,data.objects_of(row),family)
                parts = {"object":m["object"],"background":m["background"],"clutter":m["clutter"]}
                seed = scene["scene_id"]*100+v
                continuation = rows.continuation_of(processor,row,prefill,end_id)
                counts = {"n_object":int(m["object"].sum()),"n_background":int(m["background"].sum()),"n_clutter":int(m["clutter"].sum())}
                for b,plans in enumerate(batches):
                    names = ["clean","cluttered"]+list(plans)
                    swap_plans = [None,None]+[plans[n] for n in names[2:]]
                    surgery = Ceiling if family=="gemma" else hooks.Surgery
                    run = rows.run_rows(model,processor,prompt,[clean]+[image]*(len(names)-1),continuation,
                                        lambda positions:surgery(model,positions,swap_plans,parts,seed))
                    logits = run["logits"]
                    checks = {}
                    for name,plain in [("A",1),("D",0),(kv_row,1)]:
                        if name in names:
                            checks[name] = float((logits[names.index(name)]-logits[plain]).abs().max())
                    table = rows.table_rows(names,run,row,prefill,args.model,args.dataset,checks,counts)
                    # the plain rows of a picture are written once
                    results += table if b==0 else [t for t in table if t["condition"] not in ["clean","cluttered"]]
        if results:
            records.write_csv(out,results)
        else:
            # a chunk with no validation scene still leaves a file so the run can count it as done
            out.parent.mkdir(parents=True,exist_ok=True)
            out.write_text("",encoding="utf-8")
        done += 1
    print(f"ceiling {args.model} {args.dataset} worker {args.worker}: {done} new chunks of {total} in {(time.time()-started)/60:.1f} min")
