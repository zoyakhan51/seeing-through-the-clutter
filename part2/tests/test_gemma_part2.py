from types import SimpleNamespace

import numpy as np
import pytest
import torch
from transformers.models.gemma4.configuration_gemma4 import Gemma4TextConfig
from transformers.models.gemma4.modeling_gemma4 import Gemma4TextModel

from tangle import config as part1
from untangle import editors
from untangle.ceiling import pick_layers
from untangle.hooks import Ceiling
from untangle.hooks import Editing
from untangle.hooks import first_shared_layer

# a tiny random gemma 4 language model with gemma's per layer input and its last two of six layers reusing keys and values
# the picture is 256 tokens between a few question tokens like the real prompt
BEFORE = 5
AFTER = 9
LENGTH = BEFORE+part1.TOKENS+AFTER
POSITIONS = torch.arange(BEFORE,BEFORE+part1.TOKENS)
TEXT = torch.cat([torch.arange(BEFORE),torch.arange(BEFORE+part1.TOKENS,LENGTH)])


@pytest.fixture(scope="module")
def tiny_gemma():
    """The tiny language model wrapped so part 1's helpers see a gemma model, with a clean and a cluttered prompt"""
    text_config = Gemma4TextConfig(vocab_size=300,vocab_size_per_layer_input=300,hidden_size=64,intermediate_size=128,num_hidden_layers=6,
                                   num_attention_heads=4,num_key_value_heads=2,head_dim=16,hidden_size_per_layer_input=8,num_kv_shared_layers=2,
                                   layer_types=["sliding_attention","sliding_attention","full_attention","sliding_attention","sliding_attention","full_attention"],
                                   sliding_window=512,pad_token_id=0,dtype="float32")
    torch.manual_seed(0)
    language = Gemma4TextModel(text_config).eval()
    # part 1's helpers read the family from the model type and find the language part and the hand over through these names
    model = SimpleNamespace(config=SimpleNamespace(model_type="gemma4",text_config=text_config),
                            model=SimpleNamespace(language_model=language,vision_tower=None,embed_vision=torch.nn.Identity()))
    ids = torch.randint(3,300,(LENGTH,))
    with torch.no_grad():
        clean = language.embed_tokens(ids[None])[0]
        cluttered = clean.clone()
        # only the picture differs, like a clean picture and its cluttered twin with the same question
        cluttered[POSITIONS] += torch.randn(part1.TOKENS,64)
    return model,ids,clean,cluttered


def run(model,ids,rows,hook=None):
    """The last hidden states of a batch whose rows are the given embeddings, with a hook in place if one is given"""
    language = model.model.language_model
    embeds = torch.stack(rows)
    batch_ids = ids[None].repeat(len(rows),1)
    with torch.no_grad():
        # the token part of gemma's per layer input is the same for every row and the picture part comes from the embeddings
        token_part = language.get_per_layer_inputs(batch_ids,embeds)
        if hook is None:
            return language(inputs_embeds=embeds,per_layer_inputs=token_part).last_hidden_state
        with hook:
            return language(inputs_embeds=embeds,per_layer_inputs=token_part).last_hidden_state


def square_parts():
    """Object background and clutter squares for the surgery"""
    types = np.ones(part1.TOKENS,np.int8)
    types[:40] = 0
    types[200:] = 2
    return {"object":types==0,"background":types==1,"clutter":types==2}


def test_gemma_edit_rows_match_the_ceiling_rows(tiny_gemma):
    """A row with nothing switched off equals plain cluttered and the oracle edit equals the ceiling's all squares row"""
    model,ids,clean,cluttered = tiny_gemma
    layer = 1
    plain = run(model,ids,[clean,cluttered,cluttered])
    nothing = run(model,ids,[clean,cluttered,cluttered],Editing(model,POSITIONS,[None,None,(1,editors.Nothing())],layer))
    oracle = run(model,ids,[clean,cluttered,cluttered],Editing(model,POSITIONS,[None,None,(1,editors.Oracle())],layer))
    plan = {"when":layer,"object":0,"background":0,"clutter":0}
    ceiling = run(model,ids,[clean,cluttered,cluttered],Ceiling(model,POSITIONS,[None,None,plan],square_parts(),seed=1))
    assert torch.equal(nothing[2],plain[2])
    # the edit hook and the ceiling surgery give the same row because both keep gemma's per layer input cluttered
    assert torch.equal(oracle[2],ceiling[2])
    # the clean notes at one layer change what the question tokens see, but the cluttered per layer input keeps it from being clean
    assert not torch.allclose(oracle[2,TEXT],plain[2,TEXT])
    assert not torch.allclose(oracle[2,TEXT],plain[0,TEXT])


def test_gemma_layers_that_reuse_keys_and_values_cannot_reach_the_question(tiny_gemma):
    """Clean notes entering the first shared layer leave every question token exactly as cluttered and the edit hook refuses that layer"""
    model,ids,clean,cluttered = tiny_gemma
    shared = first_shared_layer(model)
    assert shared==4
    plan = {"when":shared,"object":0,"background":0,"clutter":0}
    plain = run(model,ids,[clean,cluttered,cluttered])
    kv = run(model,ids,[clean,cluttered,cluttered],Ceiling(model,POSITIONS,[None,None,plan],square_parts(),seed=1))
    assert torch.equal(kv[2,TEXT],plain[2,TEXT])
    # the picture tokens themselves do change, so the check is not passing because the hook did nothing
    assert not torch.equal(kv[2,POSITIONS],plain[2,POSITIONS])
    with pytest.raises(AssertionError,match="cannot reach the question"):
        Editing(model,POSITIONS,[None,None,(1,editors.Oracle())],shared)


def test_gemma_per_layer_input_rows(tiny_gemma):
    """A and D are exact, clean notes plus the clean per layer input from layer 0 give the clean row, and notes alone do not"""
    model,ids,clean,cluttered = tiny_gemma
    plans = [None,None,part1.SWAP["A"],part1.SWAP["D"],
             {"when":0,"object":0,"background":0,"clutter":0,"side":"after"},
             {"when":0,"object":0,"background":0,"clutter":0}]
    # the reference batch puts the plain picture each row should equal in the same place, so the cpu rounding is the same
    reference = run(model,ids,[clean,cluttered,cluttered,clean,clean,cluttered])
    mixed = run(model,ids,[clean]+[cluttered]*5,Ceiling(model,POSITIONS,plans,square_parts(),seed=1))
    assert torch.equal(mixed[2],reference[2])
    assert torch.equal(mixed[3],reference[3])
    assert torch.equal(mixed[4],reference[4])
    # with the cluttered per layer input the clutter still reaches the question even though every note was clean at layer 0
    assert not torch.allclose(mixed[5,TEXT],reference[3,TEXT])


def test_layer_rule():
    """The latest layer at or above the cutoff with the next one as second choice, and the largest share when none reaches it"""
    layers = [4,8,12,16,20,22,23]
    shares = {4:0.99,8:0.98,12:0.97,16:0.93,20:0.71,22:0.40,23:0.30}
    assert pick_layers(shares,layers,0.9)==(16,20,True)
    low = {4:0.5,8:0.6,12:0.55,16:0.4,20:0.3,22:0.2,23:0.1}
    assert pick_layers(low,layers,0.9)==(8,12,False)
    assert pick_layers({4:0.2,8:0.3},[4,8],0.9)==(8,4,False)
