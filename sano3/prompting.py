"""Iterative information-gain visual prompting (IGVP)."""

import torch
import torch.nn.functional as F


def cache_candidates(masks, vision_features):
    """Collect SAM grid coordinates and unit features once per image."""
    features = F.normalize(vision_features.squeeze(0).permute(1, 2, 0), dim=-1)
    indices = masks[0].bool().nonzero()
    ids, coords = indices[:, 0], indices[:, 1:]
    vectors = features[coords[:, 0], coords[:, 1]]
    n = masks.shape[1]
    centers = features.new_zeros(n, vectors.shape[-1])
    centers.index_add_(0, ids, vectors)
    counts = torch.bincount(ids, minlength=n).to(features.dtype)
    valid = counts > 0
    centers[valid] = F.normalize(centers[valid] / counts[valid, None], dim=-1)

    # nonzero() lists the pixels of each cluster consecutively.
    ends = counts.cumsum(0).long()
    starts = torch.zeros_like(ends)
    starts[1:] = ends[:-1]
    return coords, vectors, centers, valid, starts, ends


def candidate_pool(cache, cluster_ids, topk=3):
    """Rank the most representative tokens in each assigned cluster."""
    coords, vectors, centers, valid, starts, ends = cache
    ids = torch.as_tensor(cluster_ids, device=coords.device, dtype=torch.long)
    ids = ids[valid[ids]]
    if ids.numel() == 0:
        return None

    points, feats, local_ids = [], [], []
    for i, cluster in enumerate(ids):
        region = slice(int(starts[cluster]), int(ends[cluster]))
        cells, x = coords[region], vectors[region]
        if not len(x):
            continue
        if len(x) > topk:
            indices = torch.topk((x * centers[cluster].unsqueeze(0)).sum(-1), k=topk).indices
            cells, x = cells[indices], x[indices]
        points.append(cells)
        feats.append(x)
        local_ids.append(ids.new_full((len(x),), i))

    if not points:
        return None
    x = F.normalize(torch.cat(feats), dim=-1)
    prototypes = F.normalize(centers[ids], dim=-1)
    similarity = (x * prototypes[torch.cat(local_ids)]).sum(dim=-1)
    scores = (similarity - similarity.min()) / (similarity.max() - similarity.min() + 1e-6)
    return torch.cat(points), scores


def entropy(prob):
    """Mean binary entropy of the presence-weighted mask."""
    return -(prob * torch.log(prob + 1e-6) + (1 - prob) * torch.log(1 - prob + 1e-6)).mean()


def select_point_prompts(positive, negative, initial, run_trials, gain_threshold):
    """Compare one point of each polarity per round, keeping the better gain."""
    pools = {label: pool for label, pool in ((1, positive), (0, negative)) if pool is not None}
    if not pools:
        return None

    remaining = {label: torch.arange(len(pool[0]), device=initial.device)
                 for label, pool in pools.items()}
    points, labels = [], []
    prob, uncertainty = initial, entropy(initial)
    while True:
        trials, candidates = [], []
        for label, (coords, scores) in pools.items():
            ids = remaining[label]
            if ids.numel() == 0:
                continue
            idx = ids[torch.topk(scores[ids], k=1).indices[0]]
            candidate = coords[idx].float()
            trials.append((torch.stack(points + [candidate]),
                           torch.tensor(labels + [label], device=prob.device)))
            candidates.append((label, idx, candidate))
        if not trials:
            break

        predictions = run_trials(trials)
        best_gain, best = -1, None
        for (label, idx, point), updated in zip(candidates, predictions):
            new_entropy = entropy(updated)
            # Positive points reduce uncertainty. Negative points suppress foreground.
            gain = uncertainty - new_entropy if label else prob.mean() - updated.mean()
            if gain > best_gain:
                best_gain = gain
                best = label, idx, point, updated, new_entropy
        if best is None or best_gain < gain_threshold:
            break
        label, idx, point, prob, uncertainty = best
        points.append(point)
        labels.append(label)
        remaining[label] = remaining[label][remaining[label] != idx]

    if not points:
        return None
    return torch.stack(points), torch.tensor(labels, device=prob.device)


def append_points(prompt, trials, grid_size):
    """Convert (row, column) grid cells to normalized (x, y) token centers."""
    height, width = grid_size
    batch = len(trials)
    length = max(len(points) for points, _ in trials)
    device = trials[0][0].device
    xy = torch.zeros(length, batch, 2, device=device)
    labels = torch.zeros(length, batch, device=device, dtype=torch.long)
    padding = torch.ones(batch, length, device=device, dtype=torch.bool)
    for i, (points, signs) in enumerate(trials):
        n = len(points)
        xy[:n, i] = (points[:, [1, 0]] + 0.5) / xy.new_tensor([width, height])
        labels[:n, i] = signs
        padding[i, :n] = False
    prompt.append_points(xy, labels, padding)
