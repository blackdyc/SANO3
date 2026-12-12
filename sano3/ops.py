"""Visual primitives, relation-aware alignment and hybrid prototype injection."""

import itertools

import torch
import torch.nn.functional as F


def kmeans(features, k, seed=42, max_iter=100, tol=1e-4):
    """Lloyd's algorithm on the device holding the DINOv2 features."""
    features = features.float()
    k = min(k, len(features))
    generator = torch.Generator(device=features.device).manual_seed(seed)
    indices = torch.randperm(len(features), generator=generator, device=features.device)[:k]
    centers = features[indices].clone()
    for _ in range(max_iter):
        labels = torch.cdist(features, centers).argmin(1)
        new_centers = torch.zeros_like(centers)
        counts = torch.bincount(labels, minlength=k).to(features.dtype).unsqueeze(1)
        new_centers.index_add_(0, labels, features)
        occupied = counts.squeeze(1) > 0
        new_centers[occupied] = new_centers[occupied] / counts[occupied]
        new_centers[~occupied] = centers[~occupied]
        shift = (new_centers - centers).pow(2).sum(dim=1).sqrt().mean()
        centers = new_centers
        if shift.item() <= tol:
            break
    return torch.cdist(features, centers).argmin(1)


def hierarchical_merge(prototypes, similarity_threshold=0.85):
    """Merge the closest pair until all remaining similarities fall below the cutoff."""
    centers = prototypes.clone()
    groups = {i: [i] for i in range(len(centers))}
    while len(groups) > 1:
        active = list(groups)
        current = torch.stack([centers[i] for i in active])
        similarity = torch.mm(current, current.T)
        similarity.fill_diagonal_(-1.0)
        score, flat_index = similarity.view(-1).max(0)
        if score < similarity_threshold:
            break
        row, col = divmod(flat_index.item(), len(active))
        a, b = active[row], active[col]
        centers[a] = F.normalize((centers[a] + centers[b]) / 2.0, dim=0)
        groups[a].extend(groups.pop(b))
    return groups


def cluster_tokens(feature_map, count):
    """Cluster the DINOv2 patch grid and merge semantically similar regions."""
    _, channels, height, width = feature_map.shape
    features = F.normalize(feature_map.reshape(channels, height * width).T, dim=-1)
    labels = kmeans(features, count)
    features = F.normalize(features, dim=-1)
    prototypes = features.new_zeros(count, channels)
    counts = torch.bincount(labels, minlength=count).to(features.dtype).unsqueeze(1)
    prototypes.index_add_(0, labels, features)
    occupied = counts.squeeze(1) > 0
    prototypes[occupied] = prototypes[occupied] / counts[occupied]
    groups = hierarchical_merge(F.normalize(prototypes, dim=1))
    return labels.reshape(height, width), groups


def extract_primitives(features, cluster_map, groups):
    """Align DINOv2 regions to the SAM grid and pool their SAM features."""
    num_clusters = sum(map(len, groups.values()))
    one_hot = F.one_hot(cluster_map, num_classes=num_clusters).float()
    masks = F.interpolate(one_hot.permute(2, 0, 1).unsqueeze(0),
                          size=features.shape[-2:], mode='nearest')
    masks = torch.stack([masks[:, ids].sum(dim=1) for ids in groups.values()], dim=1)
    channels = features.shape[1]
    pixels = features.view(channels, -1)
    prototypes = []
    for mask in masks[0].flatten(1):
        valid = mask > 0.5
        if valid.any():
            prototypes.append(pixels[:, valid].mean(dim=1))
        else:
            prototypes.append(torch.zeros(channels, device=features.device))
    return F.normalize(torch.stack(prototypes), dim=1), masks


def condition_text(primitives, tokens, padding, temperature=0.1):
    """Each visual primitive attends to the unpadded tokens of every query."""
    tokens = tokens.permute(1, 0, 2)
    visual = F.normalize(primitives, dim=1)
    text = F.normalize(tokens, dim=2)
    scores = torch.einsum('kd,cnd->kcn', visual, text)
    scores = scores.masked_fill(padding.unsqueeze(0), float('-inf'))
    weights = F.softmax(scores / temperature, dim=2)
    return F.normalize(torch.einsum('kcn,cnd->kcd', weights, tokens), dim=2)


def relation_aware_matching(primitives, conditioned_text, temperature=0.1):
    """Compare Plackett-Luce ranking distributions over up to four shared queries."""
    n, queries, _ = conditioned_text.shape
    k = min(4, queries)
    visual = F.normalize(primitives, dim=1)
    similarity = (visual.unsqueeze(1) * conditioned_text).sum(dim=2)
    scores, indices = torch.topk(similarity, k=k, dim=1)
    permutations = torch.tensor(list(itertools.permutations(range(k))), device=visual.device)

    def ranking_distribution(weights):
        batch = weights.shape[0]
        expanded = weights.unsqueeze(1).repeat(1, len(permutations), 1)
        ordered = torch.gather(expanded, 2, permutations.unsqueeze(0).expand(batch, -1, -1))
        log_probs = torch.zeros(batch, len(permutations), device=visual.device)
        for i in range(k):
            numerator = ordered[:, :, i]
            denominator = ordered[:, :, i:].sum(dim=2)
            log_probs += torch.log(numerator + 1e-6) - torch.log(denominator + 1e-6)
        return torch.exp(log_probs)

    visual_dist = ranking_distribution(torch.exp(scores / temperature))
    relations = torch.bmm(conditioned_text, conditioned_text.transpose(1, 2))
    related = torch.gather(torch.exp(relations / temperature), 2,
                           indices.unsqueeze(1).expand(-1, queries, -1))
    text_dist = ranking_distribution(related.view(n * queries, k)).view(n, queries, -1)
    return (F.normalize(visual_dist, dim=1).unsqueeze(1) * F.normalize(text_dist, dim=2)).sum(2)


class GlobalPrototypeBank:
    """Maintain one running visual prototype per query across images."""

    def __init__(self, num_queries, dim, device, momentum=0.9):
        self.momentum = momentum
        self.prototypes = torch.zeros((num_queries, dim), device=device)
        self.initialized = torch.zeros(num_queries, dtype=torch.bool, device=device)

    def update(self, index, feature, confidence):
        if confidence < 0.6:
            return
        if self.initialized[index]:
            feature = self.momentum * self.prototypes[index] + (1 - self.momentum) * feature
        self.prototypes[index] = feature
        self.prototypes[index] = F.normalize(self.prototypes[index], dim=0)
        self.initialized[index] = True


def inject_prototypes(text, primitives, scores, bank, tau):
    """Assign confident primitives and append local and global tokens to each query."""
    probabilities, matches = F.softmax(scores * 10, dim=1).max(dim=1)
    assigned, confidence = {}, {}
    for cluster, (prob, index) in enumerate(zip(probabilities.tolist(), matches.tolist())):
        if prob >= tau:
            assigned.setdefault(index, []).append(cluster)
            confidence.setdefault(index, []).append(prob)

    tokens = text['language_features'].clone()
    padding = text['language_mask'].clone()
    updates = []
    active = set(assigned)
    active.update(bank.initialized.nonzero().flatten().tolist())
    for index in active:
        extra = [primitives[k] for k in assigned.get(index, [])]
        if extra:
            weights = torch.tensor(confidence[index], device=primitives.device).unsqueeze(1)
            local = (torch.stack(extra) * weights).sum(dim=0) / (weights.sum() + 1e-6)
            updates.append((index, local, max(confidence[index])))
        if bank.initialized[index]:
            extra.append(bank.prototypes[index])

        row = padding[index]
        start = torch.argmax(row.long()).item() if row.any() else max(0, len(tokens) - len(extra))
        for pos, prototype in zip(range(start, len(tokens)), extra):
            tokens[pos, index] = prototype
            padding[index, pos] = False
    return tokens, padding, assigned, updates


def reduce_synonyms(scores, query_ids, num_classes):
    """Pool presence-weighted masks without a class-by-query image tensor."""
    return torch.stack([scores[query_ids == i].max(dim=0).values for i in range(num_classes)])
