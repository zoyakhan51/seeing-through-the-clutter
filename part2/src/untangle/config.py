import os

# part 2 runs the main model on the main dataset of part 1 and the gemma replication picks its model through this variable
MODEL = os.environ.get("UNTANGLE_MODEL","qwen4b")
DATASET = "objects"

# the edit layer and the second choice of each model
# qwen's come from part 1 and gemma's from its own layer sweep on validation (stage 1a, RULES section 12)
# gemma's come from its layer sweep on the 75 validation scenes (2026-12-07): layer 16 closes 99.1% of D - A and the
# next sweep layer is 20 (45.9%), so the layer rule picks 16 with 20 as the second choice
LAYERS = {"qwen4b":(16,20),"gemma4e4b":(16,20)}

# the edit sits in the residual stream entering this decoder layer and the second choice is kept for the layer pick
# the cpu tests use a tiny model with fewer layers so they set their own layers through these variables
LAYER = int(os.environ.get("UNTANGLE_LAYER",str(LAYERS[MODEL][0])))
ALT_LAYER = int(os.environ.get("UNTANGLE_ALT_LAYER",str(LAYERS[MODEL][1])))
# activations at this layer are compared with the means saved by part 1 for the first scenes
CHECK_LAYER = int(os.environ.get("UNTANGLE_CHECK_LAYER","18"))
CHECK_SCENES = 20

# the ceiling rows give clean notes at one of these layers only to the untouched squares or to all squares
CEILING_LAYERS = [LAYER,ALT_LAYER]

# gemma 4 e4b has 42 decoder layers and its last 18 reuse the keys and values of layers 22 and 23
# so an edit entering layer 24 or later cannot reach the question and the sweep stays below it
# the sweep gives all 256 image tokens their clean notes at one of these layers on the validation scenes
LAYER_SWEEP = [int(x) for x in os.environ.get("UNTANGLE_LAYER_SWEEP","4,8,12,16,20,22,23").split(",")]
# the first layer that reuses keys and values: clean notes entering it must leave the answer exactly as cluttered
KV_CHECK_LAYER = int(os.environ.get("UNTANGLE_KV_CHECK_LAYER","24"))
# the layer rule fixed before the sweep: the edit layer is the latest sweep layer whose clean notes close at least
# this share of the gap on validation and the second choice is the next sweep layer after it
LAYER_SHARE = 0.9
# the activations kept for the editors
ACT_LAYERS = [LAYER,ALT_LAYER]

# the cross fit test splits the scenes outside validation into folds of equal size
FOLDS = 5
FOLD_SEED = 0

# settings each cheap editor chooses from on validation
ABLATE_K = [1,4,16,64]
RIDGE_RANKS = [16,64,256]
# ridge strength as a share of the mean variance of the normalised notes
RIDGE_STRENGTHS = [1e-3,1e-2,1e-1]
MLP_HIDDEN = 2048
MLP_LR = 1e-4
# training of every network editor and the cpu tests cut the epochs through the variable
BATCH = 4096
MAX_EPOCHS = int(os.environ.get("UNTANGLE_MAX_EPOCHS","50"))
PATIENCE = 3
# an editor is quiet when its mean edit on clean tokens is below this share of the mean leak on cluttered background tokens
QUIET = 0.05

# the autoencoders: a topk task block with or without a relu clutter block
SAE_TASK = 4096
SAE_K = 32
SAE_LR = 2e-4
SAE_LAMBDA_INV = 1.0
SAE_LAMBDA_AUX = 1/32
# dead task slots rebuild the error of the clean notes through the auxiliary loss
SAE_AUX_K = 512
SAE_DEAD_STEPS = 100
# lambda inv is off for this share of the most steps and then rises to its value over the same share
SAE_INV_WARMUP = 0.1
# the grid at the edit layer ordered so two workers get the same load
SAE_GRID = [{"name":f"part{c}_{l:g}","clutter":c,"l1":l,"task":SAE_TASK} for l in [3e-4,1e-3,3e-3] for c in [128,256]]
SAE_GRID += [{"name":f"plain{t}","clutter":0,"l1":0.0,"task":t} for t in [4096,8192]]

# the clutter slots checked one by one by direct ablation after the ranking
RANK_CHECK = 16
# the sweep switches off the top k ranked clutter slots or every clutter slot keeping the share alpha of each
SWEEP_K = [1,4,16,64,"all"]
SWEEP_ALPHA = [0,0.5,-0.5]
SWEEP = [f"sae{layer}_k{k}_a{a:g}" for layer in ACT_LAYERS for k in SWEEP_K for a in SWEEP_ALPHA]

# the rows the evaluation gives cluttered pictures and clean pictures in each stage as batches after the plain rows
# a cluttered picture's first sweep batch has eight rows like the ceiling run so its oracle rows can be compared exactly
EVAL_ROWS = {
    "editors":{"cluttered":[["nothing","oracle","lin_a","lin_b","mlp","mlp_random"]],"clean":[["nothing","lin_a","lin_b","mlp"]]},
    "sweep":{"cluttered":[["nothing",f"oracle{LAYER}",f"oracle{ALT_LAYER}"]+SWEEP[:3],SWEEP[3:]],"clean":[["nothing"]+SWEEP]},
    # the test keeps the oracle in a batch of eight rows so it can be compared exactly with the ceiling run
    "test":{"cluttered":[["nothing","oracle","sae","sae_random","sae_untouched","mlp"],["lin_a","lin_b","plain_sae"]],
            "clean":[["nothing","sae","sae_random","lin_a","lin_b","plain_sae","mlp"]]},
}

# the settings chosen on validation in stages 2 and 3 and frozen before the test
# the epochs are the best validation epochs so the test trains each fold for exactly that long
# the plain autoencoder switches off as many features as the partitioned one switches off clutter slots
# the chosen layer is the edit layer 16 which the cpu tests replace with a layer of their tiny model
FROZEN_BY_MODEL = {}
FROZEN_BY_MODEL["qwen4b"] = {
    "layer":LAYER,
    "partitioned":{"name":"part256_0.003","clutter":256,"l1":3e-3,"task":SAE_TASK,"epochs":41},
    "k":"all",
    "alpha":-0.5,
    "plain":{"name":"plain8192","clutter":0,"l1":0.0,"task":8192,"epochs":50,"features":256},
    "lin_a":{"k":1},
    "lin_b":{"rank":16,"strength":1e-1},
    "mlp":{"epochs":46},
}
# gemma's settings were chosen on its own validation scenes by the same rules (stages 2 and 3) and written here before its test
FROZEN_BY_MODEL["gemma4e4b"] = {
    "layer":LAYER,
    "partitioned":{"name":"part256_0.003","clutter":256,"l1":3e-3,"task":SAE_TASK,"epochs":50},
    "k":"all",
    "alpha":-0.5,
    "plain":{"name":"plain8192","clutter":0,"l1":0.0,"task":8192,"epochs":50,"features":256},
    "lin_a":{"k":1},
    "lin_b":{"rank":16,"strength":1e-1},
    "mlp":{"epochs":34},
}
FROZEN = FROZEN_BY_MODEL[MODEL]
# the test trains every editor again on each fold and the two gpus share these jobs so both take about as long
CROSSFIT_JOBS = [(fold,family) for family in ["plain","partitioned","cheap"] for fold in range(FOLDS)]
# the editors whose leak left and version information the mechanism tables read from the saved activations
MECHANISM = ["sae","sae_random","lin_a","lin_b","plain_sae","mlp"]
