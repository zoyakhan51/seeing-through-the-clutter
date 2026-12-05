import argparse
import time

import numpy as np
import torch

from tangle import config as part1
from tangle import data
from tangle import model as qwen
from tangle import records
from tangle import work
from untangle import config
from untangle import rows
from untangle import sae as autoencoder
from untangle.hooks import Editing
from untangle.hooks import Gradients
from untangle.paths import EDITORS
from untangle.paths import RANK
from untangle.ranking import ranked

parser = argparse.ArgumentParser(description="rank the clutter slots by attribution on validation and check the top ones by direct ablation")
parser.add_argument("dataset",choices=list(part1.DATASETS))
parser.add_argument("--model",default=config.MODEL,choices=list(part1.MODELS))
parser.add_argument("--worker",type=int,default=0)
parser.add_argument("--workers",type=int,default=1)
parser.add_argument("--ablate",action="store_true",help="switch off the top ranked slots one at a time")
parser.add_argument("--split",default="validation")


def load_saes(folder,device):
    """The chosen autoencoder of every edit layer with its normalisation on the device"""
    out = {}
    for layer in config.ACT_LAYERS:
        sae,saved = autoencoder.load(folder/f"layer{layer}"/"sae.pt")
        out[layer] = (sae.to(device),saved["mean"].to(device),saved["scale"])
    return out


def attribution(model,saes,inputs,positions,continuation):
    """First order gain in log probability from removing each clutter slot at each layer and the plain log probability"""
    for factor in [1024.0,1.0]:
        # the gradient runs through a float16 model so the loss is scaled up and the scale taken off again
        grads = Gradients(model,list(saes))
        with grads,torch.enable_grad():
            logp = rows.answer_logprob(rows.answer_logits(model,inputs,continuation),continuation)[0]
            (logp*factor).backward()
        # a model split over two gpus keeps each layer's notes on its own gpu so the positions follow them
        g = {layer:grads.kept[layer].grad[0,positions.to(grads.kept[layer].device)].float()/factor for layer in saes}
        finite = all(bool(torch.isfinite(v).all()) for v in g.values())
        if finite:
            break
    gains = {}
    for layer,(sae,mean,scale) in saes.items():
        h = grads.kept[layer][0,positions.to(grads.kept[layer].device)].detach().float()
        with torch.no_grad():
            sae.to(h.device)
            _,clutter,_ = sae.codes((h-mean.to(h.device))*scale)
            # removing slot i moves every token by minus its activation times its direction over the scale
            gains[layer] = (-(clutter*(g[layer]@sae.decoder[:,sae.task:])).sum(0)/scale).cpu().numpy()
    return gains,float(logp),int(not finite)


if __name__=="__main__":
    args = parser.parse_args()
    started = time.time()
    folder = EDITORS/args.model/args.dataset
    model,processor = qwen.load(args.model)
    model.requires_grad_(False)
    prefill = part1.DATASETS[args.dataset]["prefill"]
    end_id = qwen.end_token(model,processor)
    saes = load_saes(folder,model.device)
    tops = {layer:ranked(folder,layer)[:config.RANK_CHECK] for layer in saes} if args.ablate else {}
    kind = "ablate" if args.ablate else "attrib"
    chunks,total = work.my_chunks(args.dataset,args.worker,args.workers)
    done = 0
    for k,chunk in chunks:
        out = RANK/args.model/args.dataset/kind/f"chunk_{k:03d}.{'csv' if args.ablate else 'npz'}"
        if out.exists():
            continue
        if work.past_deadline():
            print(f"rank {args.model} {args.dataset}: stopping at the deadline before chunk {k}")
            break
        found = {"image_id":[],"version":[],"scene_id":[],"logprob":[],"nonfinite":[],**{f"gain{layer}":[] for layer in saes}}
        table = []
        for scene in chunk:
            if scene["split"]!=args.split:
                continue
            pictures = [data.load_image(args.dataset,row) for row in scene["rows"]]
            prompt = qwen.prompt_text(processor,scene["rows"][0]["question"],prefill)
            for v,row in enumerate(scene["rows"]):
                if v==0:
                    continue
                continuation = rows.continuation_of(processor,row,prefill,end_id)
                if args.ablate:
                    edits = [(layer,slot,r+1) for layer,slots in tops.items() for r,slot in enumerate(slots)]
                    inputs = qwen.batch_inputs(model,processor,prompt,[pictures[v]]*(1+len(edits)))
                    qwen.check_picture(model,inputs)
                    positions = qwen.image_positions(model,inputs["input_ids"])
                    plan = [None]+[(0,autoencoder.SlotEdit(saes[l][0],saes[l][1],saes[l][2],[saes[l][0].task+s],0),l) for l,s,_ in edits]
                    scored = rows.score_rows(model,inputs,positions,continuation,lambda p:Editing(model,p,plan,config.LAYER))
                    for e,(layer,slot,r) in enumerate(edits):
                        table.append({"image_id":row["image_id"],"scene_id":int(row["scene_id"]),"version":row["version"],"layer":layer,"slot":slot,
                                      "rank":r,"logprob":round(scored["logprob"][e+1],5),"logprob_gain":scored["logprob"][e+1]-scored["logprob"][0]})
                    continue
                inputs = qwen.batch_inputs(model,processor,prompt,[pictures[v]])
                qwen.check_picture(model,inputs)
                positions = qwen.image_positions(model,inputs["input_ids"]).to(model.device)
                gains,logp,nonfinite = attribution(model,saes,inputs,positions,continuation)
                found["image_id"].append(row["image_id"])
                found["version"].append(row["version"])
                found["scene_id"].append(int(row["scene_id"]))
                found["logprob"].append(logp)
                found["nonfinite"].append(nonfinite)
                for layer in saes:
                    found[f"gain{layer}"].append(gains[layer])
        if args.ablate:
            if table:
                records.write_csv(out,table)
            else:
                # a chunk with no validation scene still leaves a file so the run can count it as done
                out.parent.mkdir(parents=True,exist_ok=True)
                out.write_text("",encoding="utf-8")
        else:
            arrays = {name:np.array(values) for name,values in found.items() if not name.startswith("gain")}
            for layer,(sae,_,_) in saes.items():
                arrays[f"gain{layer}"] = np.array(found[f"gain{layer}"],dtype=np.float32).reshape(-1,sae.clutter)
            records.write_npz(out,arrays)
        done += 1
    print(f"rank {kind} {args.model} {args.dataset} worker {args.worker}: {done} new chunks of {total} in {(time.time()-started)/60:.1f} min")
