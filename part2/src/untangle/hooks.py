from tangle.hooks import Surgery
from tangle.hooks import hidden_of
from tangle.hooks import parts_of
from tangle.hooks import with_hidden
from tangle.model import family_of


def side_of(args,kwargs):
    """Take gemma's extra per layer input out of the arguments of a decoder layer"""
    return args[1] if len(args)>1 else kwargs.get("per_layer_input")


def with_side(args,kwargs,side):
    """Put a new per layer input back into the arguments of a decoder layer"""
    if len(args)>1:
        return (args[0],side,*args[2:]),kwargs
    return args,dict(kwargs,per_layer_input=side)


def first_shared_layer(model):
    """The first decoder layer that reuses the keys and values of an earlier layer, or the number of layers if none does"""
    text = model.config.text_config if hasattr(model.config,"text_config") else model.config
    return text.num_hidden_layers-(getattr(text,"num_kv_shared_layers",0) or 0)


class Editing:
    """Give every edit row of a batch the image notes of its source row changed by its editor at one decoder layer"""

    def __init__(self,model,positions,rows,layer,keep=False):
        # rows has one entry per batch row and an edit row holds its source row and its editor and may name its own layer
        # an editor takes the source notes and the notes of row 0 and gives the new notes
        # gemma also feeds every layer an input built from the starting notes which this hook never edits:
        # an edit row gets its source row's per layer input at every layer so it stays exactly the cluttered one
        self.family = family_of(model)
        self.model = model
        self.positions = positions
        self.rows = rows
        self.layer = layer
        self.layers = [None if row is None else (row[2] if len(row)>2 else layer) for row in rows]
        self.last = max([l for l in self.layers if l is not None],default=-1)
        # the question reads the picture only through layers that make their own keys and values
        shared = first_shared_layer(model)
        assert self.last<shared,f"an edit entering layer {self.last} cannot reach the question because layers {shared} and later reuse earlier keys and values"
        self.keep = keep
        self.kept = {}
        self.handles = []

    def before_layer(self,i):
        """Make the hook that copies the source notes before the edit layer and edits them at it"""
        def hook(module,args,kwargs):
            hidden = hidden_of(args,kwargs)
            # only the first pass over the prompt carries the image tokens
            if hidden.shape[1]==1:
                return None
            # nothing changes after the last edit layer except gemma's per layer input which is copied at every layer
            if i>self.last:
                return self.copy_side(args,kwargs) if self.family=="gemma" else None
            positions = self.positions.to(hidden.device)
            hidden = hidden.clone()
            for r,row in enumerate(self.rows):
                if row is None or i>self.layers[r]:
                    continue
                source,editor = row[:2]
                notes = hidden[source,positions]
                if i<self.layers[r]:
                    # copying the source notes exactly so the row carries no rounding of its own before the edit
                    hidden[r,positions] = notes
                    continue
                first = hidden[0,positions]
                out = editor(notes,first)
                assert out.shape==notes.shape and out.dtype==notes.dtype,"an editor must keep the shape and type of the notes"
                hidden[r,positions] = out
                if self.keep:
                    self.kept[r] = (notes.clone(),first.clone(),out.clone())
            args,kwargs = with_hidden(args,kwargs,hidden)
            if self.family=="gemma":
                return self.copy_side(args,kwargs)
            return args,kwargs
        return hook

    def copy_side(self,args,kwargs):
        """Give every edit row its source row's per layer input at the image tokens so it carries no rounding of its own"""
        side = side_of(args,kwargs)
        if side is None:
            return args,kwargs
        positions = self.positions.to(side.device)
        side = side.clone()
        for r,row in enumerate(self.rows):
            if row is None:
                continue
            side[r,positions] = side[row[0],positions]
        return with_side(args,kwargs,side)

    def __enter__(self):
        _,language = parts_of(self.model)
        for i,layer in enumerate(language.layers):
            self.handles.append(layer.register_forward_pre_hook(self.before_layer(i),with_kwargs=True))
        return self

    def __exit__(self,*exc):
        for handle in self.handles:
            handle.remove()
        # the same hook is entered again for the scoring pass
        self.handles = []


class Gradients:
    """Keep the residual entering each chosen decoder layer so a backward pass leaves its gradient there"""

    def __init__(self,model,layers):
        self.model = model
        self.layers = sorted(layers)
        self.kept = {}
        self.handles = []

    def before_layer(self,i):
        """Make the hook that starts the graph at the first chosen layer and keeps the gradient at the others"""
        def hook(module,args,kwargs):
            hidden = hidden_of(args,kwargs)
            if i==self.layers[0]:
                # the model's weights are frozen so the graph starts here
                hidden = hidden.detach().requires_grad_(True)
                self.kept[i] = hidden
                return with_hidden(args,kwargs,hidden)
            hidden.retain_grad()
            self.kept[i] = hidden
            return None
        return hook

    def __enter__(self):
        _,language = parts_of(self.model)
        for i in self.layers:
            self.handles.append(language.layers[i].register_forward_pre_hook(self.before_layer(i),with_kwargs=True))
        return self

    def __exit__(self,*exc):
        for handle in self.handles:
            handle.remove()
        self.handles = []


class Ceiling(Surgery):
    """Part 1's surgery with gemma's per layer input set for every row at every layer by a rule that names it

    A row cut at one layer keeps the cluttered per layer input everywhere unless its plan says "side":"after",
    which gives it the clean per layer input on its clean squares from the cut layer on. So a plain cut row changes
    only the notes at one layer, exactly like the edit hook, and the "after" row shows how much clutter the per
    layer input still carries. Rows that run at every layer (A, D) mix the per layer input like part 1.
    Qwen has no per layer input so for qwen this is part 1's surgery unchanged.
    """

    def before_layer(self,layer):
        """Make part 1's hook and then set gemma's per layer input of every mixed row"""
        part1 = super().before_layer(layer)
        def hook(module,args,kwargs):
            out = part1(module,args,kwargs)
            if self.family!="gemma" or hidden_of(args,kwargs).shape[1]==1:
                return out
            if out is not None:
                args,kwargs = out
            return self.set_side(args,kwargs,layer)
        return hook

    def mix_side_input(self,args,kwargs,rows,layer):
        """Leave the per layer input to set_side which runs at every layer and not only where part 1 swaps notes"""
        return args,kwargs

    def set_side(self,args,kwargs,layer):
        """Give every mixed row the per layer input its plan names at this layer"""
        side = side_of(args,kwargs)
        if side is None:
            return args,kwargs
        positions = self.positions.to(side.device)
        side = side.clone()
        clean = side[0,positions].clone()
        cluttered = side[1,positions].clone()
        for r,plan in enumerate(self.plans):
            if plan is None:
                continue
            when = plan["when"]
            if when=="all":
                side[r,positions] = self.mix(r,clean,cluttered,layer,salt=500)
            elif isinstance(when,int) and plan.get("side")=="after" and layer>=when:
                # mixing as at the cut layer so the clean squares take the clean per layer input
                side[r,positions] = self.mix(r,clean,cluttered,when,salt=500)
            else:
                side[r,positions] = cluttered
        return with_side(args,kwargs,side)

