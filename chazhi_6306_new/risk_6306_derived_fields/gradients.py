"""Fixed training-batch gradient diagnostics; never modifies the optimizer."""
import itertools
import numpy as np
import torch
from .loss import auxiliary_terms
from ._base.loss import objective as base_objective


def diagnostic_ids(stage, maximum=4):
    high = stage.events.loc[(stage.events.band == 2) & stage.events.day_index.isin(stage.train), 'day_index']
    priority = list(sorted(set(high.astype(int))))[:max(1, maximum//2)]
    return np.array(list(dict.fromkeys(priority+stage.train.tolist()))[:maximum], int)


def measure(model, stage, norms, device, epoch, weights):
    ids = diagnostic_ids(stage); c, e = stage.targets(ids)
    x = {k: torch.from_numpy(v).to(device) for k, v in stage.inputs(ids).items()}
    c = torch.from_numpy(c).to(device); e = torch.from_numpy(e.astype(np.float32)).to(device)
    was_training = model.training; model.eval()
    pred = model(x); _, parts = base_objective(pred, c, e, 'coupled', norms)
    tasks = dict(base_count=parts['count'], base_energy=parts['energy'], base=parts['count']+parts['energy'])
    tasks.update(auxiliary_terms(pred, c, e, norms))
    named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    grads = {}
    for task, value in tasks.items():
        g = torch.autograd.grad(value, [p for _, p in named], retain_graph=True, allow_unused=True)
        grads[task] = [torch.zeros_like(p).flatten().detach() if v is None else v.flatten().detach()
                       for (_, p), v in zip(named, g)]
    rows = []
    groups = {'all': list(range(len(named))),
              'backbone': [i for i, (n, _) in enumerate(named) if n.startswith('backbone.')],
              'heads': [i for i, (n, _) in enumerate(named) if not n.startswith('backbone.')]}
    for group, indices in groups.items():
        vectors = {k: torch.cat([v[i] for i in indices]).double() for k, v in grads.items()}
        for left, right in itertools.combinations(tasks, 2):
            a, b = vectors[left], vectors[right]; na, nb = float(a.norm()), float(b.norm())
            cosine = float(torch.dot(a, b)/(a.norm()*b.norm())) if na > 0 and nb > 0 else np.nan
            rows.append(dict(epoch=epoch, group=group, left=left, right=right,
                norm_left=na, norm_right=nb, cosine=cosine,
                weight_left=weights.get(left, 1. if left.startswith('base') else 0.),
                weight_right=weights.get(right, 1. if right.startswith('base') else 0.),
                training_ids=';'.join(map(str, ids)), conditional='fixed illustrative training batch; not causal proof'))
    model.train(was_training)
    return rows
