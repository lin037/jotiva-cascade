"""Learn a residual linear map and fold it into the deployed whitening matrix."""
import numpy as np

from data import LANGS
from domains import SCENARIOS, by_intent, english, scenarios
from features import enc, un


def libraries(books):
    bank, intents = english()[0]
    chinese = scenarios("train")
    cross = {key: chinese[title] for key, title in SCENARIOS.items()}
    groups = [bank, intents, chinese, cross, *[by_intent(lang) for lang in LANGS]]
    if books:
        groups.append({title: examples for book in books for title, examples in book.items()})
    return groups


def train(offset, projection, books, *, steps=140, seed=11):
    import torch
    import torch.nn.functional as nn

    def encode(texts):
        return torch.from_numpy(un((enc(texts) - offset) @ projection).astype("f"))

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    collections = [(encode(list(book)), [encode(notes) for notes in book.values()])
                   for book in libraries(books)]
    residual = torch.zeros((256, 256), requires_grad=True)
    identity = torch.eye(256)
    optimizer = torch.optim.Adam([residual], lr=.0025)
    anneal = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps)
    for _ in range(steps):
        optimizer.zero_grad()
        transform = identity + residual
        losses = []
        for dataset in rng.choice(len(collections), 5, replace=False):
            descriptions, groups = collections[dataset]
            count = min(len(groups), 32)
            selected = rng.choice(len(groups), count, replace=False)
            length = min(min(len(groups[i]) for i in selected), 10)
            batch = torch.stack([groups[i][torch.randperm(len(groups[i]))[:length]]
                                 for i in selected])
            notes = nn.normalize(batch @ transform, dim=-1)
            folders = nn.normalize(descriptions[selected] @ transform, dim=-1)
            queries = notes[:, 3:].reshape(-1, 256)
            target = torch.arange(count).repeat_interleave(length - 3)

            # Independently sample empty, sparse and populated directories.
            shots = torch.randint(4, (count,))
            mask = torch.arange(3)[None, :] < shots[:, None]
            refs = notes[:, :3]
            centers = nn.normalize((refs * mask[:, :, None]).sum(1), dim=1)
            similarities = (queries @ refs.reshape(-1, 256).T).reshape(len(queries), count, 3)
            nearest = similarities.masked_fill(~mask, -2.).amax(-1)
            base = queries @ folders.T
            scores = torch.where(shots[None, :] == 0, base,
                                 .35 * base + .5 * queries @ centers.T + .15 * nearest)

            # After removing the correct choice the former second and third
            # place scores determine the cost of making a false recommendation.
            positive = scores[torch.arange(len(queries)), target]
            negative = scores.masked_fill(nn.one_hot(target, count).bool(), -2.)
            top, second = negative.topk(2).values.T
            present = positive + 2.1 * (positive - top)
            missing = top + 2.1 * (top - second)
            losses.append(.4 * nn.cross_entropy(scores * 14., target)
                          + nn.softplus((.78 - present) * 8.).mean() / 4.
                          + 1.5 * nn.softplus((missing - .54) * 8.).mean() / 4.)
        loss = torch.stack(losses).mean() + .006 * residual.square().sum()
        if not torch.isfinite(loss):
            raise ValueError("Non-finite projection loss")
        loss.backward()
        optimizer.step()
        anneal.step()
    return projection @ (identity + residual).detach().numpy()
