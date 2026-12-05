import argparse
import math
import os
import shutil
import subprocess
import sys
import time

from tangle import config as part1
from tangle import data
from tangle import records
from tangle.paths import MODELS
from tangle.paths import RESULTS
from untangle import config
from untangle.paths import ACTS_CHECK
from untangle.paths import CEILING
from untangle.paths import EDITORS
from untangle.paths import EVAL
from untangle.paths import MECHANISM
from untangle.paths import RANK

# every gpu stage of part 2 with the worker that runs it and the files it leaves
# a single stage runs as one process and is done when its file exists
# a stage marked no_model trains or reads saved activations only so each gpu runs its own worker even for a split model
# a stage marked frozen needs the frozen settings of the test
STAGES = {
    # gemma's stage 1a: clean notes at each sweep layer on the validation scenes, which picks its edit layer
    "layersweep":{"module":"untangle.ceiling","folder":CEILING,"pattern":"sweep/chunk_*.csv","args":["--sweep"]},
    "ceiling":{"module":"untangle.ceiling","folder":CEILING,"pattern":"chunk_*.csv"},
    "acts":{"module":"untangle.acts","folder":ACTS_CHECK,"pattern":"chunk_*.npz"},
    "fit":{"module":"untangle.fit","folder":EDITORS,"single":f"layer{config.LAYER}/fit.csv"},
    "evaluate":{"module":"untangle.evaluate","folder":EVAL,"pattern":"editors/chunk_*.csv","args":["--rows","editors"]},
    # the grid of autoencoders is shared by the gpus and is done when every setting has its summary
    "fitsae":{"module":"untangle.fit_sae","folder":EDITORS,"pattern":f"layer{config.LAYER}/sae_*.json","expected":len(config.SAE_GRID),"no_model":True},
    "choose":{"module":"untangle.choose","folder":EDITORS,"single":f"layer{config.LAYER}/choice.json"},
    "attrib":{"module":"untangle.rank","folder":RANK,"pattern":"attrib/chunk_*.npz"},
    "rank":{"module":"untangle.ranking","folder":EDITORS,"single":f"layer{config.ALT_LAYER}/rank.csv"},
    "ablate":{"module":"untangle.rank","folder":RANK,"pattern":"ablate/chunk_*.csv","args":["--ablate"]},
    "sweep":{"module":"untangle.evaluate","folder":EVAL,"pattern":"sweep/chunk_*.csv","args":["--rows","sweep"]},
    # the test trains every editor again on each fold and is done when every job has its summary
    "crossfit":{"module":"untangle.crossfit","folder":EDITORS,"pattern":"crossfit/fold*/*.json","expected":len(config.CROSSFIT_JOBS),"no_model":True,"frozen":True},
    "mechanism":{"module":"untangle.mechanism","folder":MECHANISM,"pattern":"chunk_*.npz","no_model":True,"frozen":True},
    "test":{"module":"untangle.evaluate","folder":EVAL,"pattern":"test/chunk_*.csv","args":["--rows","test"],"frozen":True},
}
# kaggle gives two t4 gpus
GPUS = 2

parser = argparse.ArgumentParser(description="run the gpu stages of part 2 on kaggle")
parser.add_argument("--stages",nargs="+",required=True,choices=list(STAGES))
parser.add_argument("--model",default=config.MODEL,choices=list(part1.MODELS))
parser.add_argument("--dataset",default=config.DATASET,choices=list(part1.DATASETS))
args = parser.parse_args()
# the settings are read when config is imported so the model must be named there too (UNTANGLE_MODEL)
assert args.model==config.MODEL,f"run_all got --model {args.model} but config was loaded for {config.MODEL}: set UNTANGLE_MODEL"
for name in args.stages:
    if name!="layersweep":
        assert config.LAYER>=0 and config.ALT_LAYER>=0,f"stage {name} needs the edit layers of {args.model}: run the layer sweep and write them in config.LAYERS"
    if STAGES[name].get("frozen"):
        assert config.FROZEN is not None,f"stage {name} needs the frozen settings of {args.model}: choose them on validation and write them in config.FROZEN_BY_MODEL"

start = time.time()
env = dict(os.environ,TANGLE_START=str(start))
manifest = {"started":time.strftime("%Y-%m-%d %H:%M:%S"),"model":args.model,"dataset":args.dataset,"steps":[]}


def run(name,commands):
    """Run commands side by side and record their exit codes time and free disk in the manifest"""
    began = time.time()
    processes = [subprocess.Popen(command,env=command_env) for command,command_env in commands]
    codes = [p.wait() for p in processes]
    step = {"step":name,"exit_codes":codes,"minutes":round((time.time()-began)/60,2),"free_disk_gb":round(shutil.disk_usage("/tmp").free/1e9)}
    manifest["steps"].append(step)
    records.write_json(RESULTS/"manifest.json",manifest)
    print(f"step {step}")
    return step


run("fetch data",[([sys.executable,"-m","tangle.fetch","data"],env)])
run(f"fetch {args.model}",[([sys.executable,"-m","tangle.fetch",args.model],env)])
copies = part1.MODELS[args.model]["copies"]
for name in args.stages:
    stage = STAGES[name]
    if (time.time()-start)/3600>part1.GEN_DEADLINE_H:
        manifest["steps"].append({"step":name,"skipped":"deadline"})
        records.write_json(RESULTS/"manifest.json",manifest)
        continue
    folder = stage["folder"]/args.model/args.dataset
    # a model split over both gpus runs one worker but a stage without the model can still use both gpus
    own_gpu = copies>1 or stage.get("no_model",False)
    workers = 1 if "single" in stage else (max(copies,GPUS) if stage.get("no_model") else copies)
    commands = []
    for w in range(workers):
        # each copy of a small model gets its own gpu
        worker_env = dict(env,CUDA_VISIBLE_DEVICES=str(w)) if own_gpu and workers>1 else env
        commands.append(([sys.executable,"-m",stage["module"],args.dataset,"--model",args.model,"--worker",str(w),"--workers",str(workers),*stage.get("args",[])],worker_env))
    step = run(name,commands)
    # judging success by the files because a process can exit badly after saving its work
    if "single" in stage:
        expected = 1
        have = int((folder/stage["single"]).exists())
    else:
        limit = int(os.environ.get("TANGLE_SCENES","0")) or None
        size = int(os.environ.get("TANGLE_CHUNK",str(part1.CHUNK)))
        expected = stage.get("expected",math.ceil(len(data.load_scenes(args.dataset,limit))/size))
        have = len(list(folder.glob(stage["pattern"])))
    step["chunks"] = f"{have}/{expected}"
    if have==expected:
        records.write_json(folder/"done.json",{"model":args.model,"revision":part1.MODELS[args.model]["revision"],"dataset":args.dataset,"chunks":expected,"minutes":step["minutes"]})
    records.write_json(RESULTS/"manifest.json",manifest)
shutil.rmtree(MODELS/args.model,ignore_errors=True)

manifest["hours"] = round((time.time()-start)/3600,2)
manifest["complete"] = [s["step"] for s in manifest["steps"] if "chunks" in s and s["chunks"].split("/")[0]==s["chunks"].split("/")[1]]
records.write_json(RESULTS/"manifest.json",manifest)
print(f"run finished in {manifest['hours']} h with {len(manifest['complete'])} complete steps")
