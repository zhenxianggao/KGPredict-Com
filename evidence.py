"""Training-only disease transfer, sparse typed gene coverage and network proximity.

Every feature that reads training labels excludes the disease being scored, so a
training disease never sees its own positives (leave-one-out)."""

import logging
from collections import Counter, defaultdict
from functools import lru_cache
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from data import pair_id

LOG = logging.getLogger(__name__)
# Gene-network distances above this are treated as unreachable (distance MAX_DEPTH + 1).
MAX_DEPTH = 8
# Per-disease context read by the gated fusion: has KG drug links, log gene count,
# log comorbidity-neighbor count, log gene-neighbor count.
CONTEXT_FEATURES = 4


def grouped(edges):
    result = defaultdict(set)
    for src, dst in edges:
        result[src].add(dst)
    return result


def feature_count(extra, drug, network, compat=False, version=1):
    """Width of the per-pair feature vector; old checkpoints keep their prefix order.

    Version 2 drops the network-availability column, which duplicated the
    drug-target availability flag, and allows the compatibility block."""
    network_width = 4 if version == 1 else 3
    return (5 + 3 * bool(extra) + 8 * bool(drug) + network_width * bool(network)
            + 5 * bool(compat))


def pairs_within(drugs, n):
    """Pair ids of every unordered pair from a sorted drug array."""
    a, b = np.triu_indices(len(drugs), k=1)
    return pair_id(drugs[a], drugs[b], n).astype(np.int64)


def hashed_mask(start, stop, seed, rate, device):
    """Deterministic pseudo-random pair mask, identical for both full-space passes."""
    ids = torch.arange(start, stop, device=device, dtype=torch.int64)
    return ((ids * 2654435761 + seed) % 2147483647).double() / 2147483647 < rate


class SparseValues:
    def __init__(self, values):
        keys = sorted(values)
        self.keys = np.asarray(keys, dtype=np.int64)
        self.values = np.asarray([values[k] for k in keys], dtype=np.float32)

    def block(self, start, stop):
        lo, hi = self.keys.searchsorted([start, stop])
        return self.keys[lo:hi] - start, self.values[lo:hi]


def degree_bins(degree, members, minimum=100):
    """Guney-style degree bins: genes sorted by degree, each bin at least `minimum`
    genes, and every gene of one degree kept in the same bin."""
    order = members[np.argsort(degree[members], kind="stable")]
    edges, start = [], 0
    while start < len(order):
        stop = min(len(order), start + minimum)
        # Never split a degree value across two bins.
        while stop < len(order) and degree[order[stop]] == degree[order[stop - 1]]:
            stop += 1
        edges.append(order[start:stop])
        start = stop
    if len(edges) > 1 and len(edges[-1]) < minimum:        # fold a short tail back
        tail = edges.pop()
        edges[-1] = np.concatenate((edges[-1], tail))
    bin_of = np.full(len(degree), -1, dtype=np.int64)
    for index, genes in enumerate(edges):
        bin_of[genes] = index
    if (bin_of[members] < 0).any():
        raise ValueError("Degree binning left genes unassigned")
    return bin_of, edges


def gene_network_bfs(adjacency, sources, n_genes, device, batch=512):
    """Unweighted shortest-path distances from each source gene, capped at MAX_DEPTH + 1."""
    out = np.empty((n_genes, len(sources)), dtype=np.uint8)
    for lo in range(0, len(sources), batch):
        src = torch.as_tensor(sources[lo:lo + batch], device=device)
        cols = torch.arange(len(src), device=device)
        frontier = torch.zeros((n_genes, len(src)), device=device)
        frontier[src, cols] = 1
        reached = frontier.bool()
        dist = torch.full((n_genes, len(src)), MAX_DEPTH + 1, dtype=torch.uint8, device=device)
        dist[reached] = 0
        for depth in range(1, MAX_DEPTH + 1):
            nxt = (torch.sparse.mm(adjacency, frontier) > 0) & ~reached
            if not nxt.any():
                break
            dist[nxt] = depth
            reached |= nxt
            frontier = nxt.float()
        out[:, lo:lo + len(src)] = dist.cpu().numpy()
    return out


class Evidence:
    def __init__(self, data, gene_neighbors, extra=True, drug=False, network=False,
                 compat=False, version=1, device="cpu", network_zscore=True,
                 network_permutations=50, network_seed=42):
        self.n = data.n_drugs
        self.extra, self.drug, self.network = extra, drug, network
        self.compat, self.version = compat, version
        self.network_zscore = network_zscore
        self.network_permutations = network_permutations
        self.network_seed = network_seed
        if compat and not (network and version >= 2):
            raise ValueError("Compatibility evidence needs network evidence and version 2")
        self.gene_neighbors = gene_neighbors
        self.train = data.by_disease["train"]
        self.neighbors = grouped(data.roles["disease_neighbors"])
        self.neighbor_degree = Counter(dst for _, dst in data.roles["disease_neighbors"])
        self.disease_genes = grouped(data.roles["disease_gene"])
        self.drug_genes = grouped(data.roles["drug_gene"])
        self.gene_drugs = {g: np.array(sorted(drugs), dtype=np.int64)
                           for g, drugs in grouped((g, i) for i, g in
                                                  data.roles["drug_gene"]).items()}
        self.gene_diseases = grouped((g, d) for d, genes in self.disease_genes.items()
                                     for g in genes)
        self.gene_weight = {g: 1 / np.sqrt(len(ds))
                            for g, ds in self.gene_diseases.items()}
        self.disease_weight = {d: sum(self.gene_weight[g] for g in genes)
                               for d, genes in self.disease_genes.items()}
        self.has_drug_gene = np.array([i in self.drug_genes for i in range(self.n)])
        # KG drug-disease links and the number of training diseases using each pair.
        # A training disease's own positives are subtracted per batch (leave-one-out),
        # so the count never encodes the label being fitted.
        self.disease_drugs = grouped((d, i) for i, d in data.roles["drug_disease_positive"])
        self.pair_count = np.zeros(data.n_pairs, dtype=np.float32)
        for pairs in self.train.values():
            np.add.at(self.pair_count, pairs, 1)
        # Drug level: which drugs each training disease combines, and in how many
        # training diseases each drug appears in any positive combination.
        train_rows = data.splits["train"]
        self.train_drugs = {d: np.unique(train_rows[train_rows[:, 0] == d, 1:])
                            for d in self.train}
        self.drug_count = np.zeros(self.n, dtype=np.float32)
        for drugs in self.train_drugs.values():
            self.drug_count[drugs] += 1
        if compat:
            # Co-usage: both drugs used by one training disease but not as one of its
            # positive pairs, so it carries no exact-pair label.
            self.co_pairs = {}
            self.co_count = np.zeros(data.n_pairs, dtype=np.float32)
            for d, drugs in self.train_drugs.items():
                pairs = np.setdiff1d(pairs_within(drugs, self.n), self.train[d])
                self.co_pairs[d] = pairs
                self.co_count[pairs] += 1
        if network:
            self._build_network(data, device)
        self._device_cache = {}

    def _build_network(self, data, device):
        """Closest-distance proximity and target separation on the gene-gene graph."""
        start = perf_counter()
        if "gene" not in data.offset:
            raise ValueError("Network evidence needs a gene entity type")
        offset, n_genes = data.offset["gene"], len(data.ids["gene"])
        parts = []
        for _, direction, edge in data.edges:
            if direction:
                continue
            local = edge - offset
            keep = ((local >= 0) & (local < n_genes)).all(0) & (local[0] != local[1])
            parts.append(local[:, keep])
        edges = np.concatenate(parts, axis=1) if parts else np.empty((2, 0), np.int64)
        edges = np.unique(np.concatenate((edges, edges[::-1]), axis=1), axis=1)
        if not edges.shape[1]:
            raise ValueError("Network evidence needs gene-gene edges in the KG")
        self.in_network = np.zeros(n_genes, dtype=bool)
        self.in_network[edges.ravel()] = True
        adjacency = torch.sparse_coo_tensor(
            torch.as_tensor(edges), torch.ones(edges.shape[1]),
            (n_genes, n_genes)).coalesce().to(device)

        targets = sorted({g for genes in self.drug_genes.values() for g in genes
                          if self.in_network[g]})
        column = {g: c for c, g in enumerate(targets)}
        target_dist = gene_network_bfs(adjacency, np.asarray(targets, dtype=np.int64),
                                       n_genes, device)
        cap = MAX_DEPTH + 1
        # drug_dist[g, k]: distance from gene g to the closest target of drug k.
        self.drug_dist = np.full((n_genes, self.n), cap, dtype=np.uint8)
        self.drug_in_network = np.zeros(self.n, dtype=bool)
        target_rows = {}
        self_distance = np.zeros(self.n, dtype=np.float32)
        for k in range(self.n):
            genes = sorted(g for g in self.drug_genes.get(k, ()) if self.in_network[g])
            if not genes:
                continue
            cols = [column[g] for g in genes]
            self.drug_in_network[k] = True
            self.drug_dist[:, k] = target_dist[:, cols].min(1)
            target_rows[k] = np.asarray(genes, dtype=np.int64)
            if len(genes) > 1:
                within = target_dist[genes][:, cols].astype(np.float32)
                np.fill_diagonal(within, np.inf)
                self_distance[k] = within.min(1).mean()
        # mean_to[a, b]: mean over a's targets of the distance to b's closest target.
        mean_to = np.zeros((self.n, self.n), dtype=np.float32)
        sizes = np.zeros(self.n, dtype=np.float32)
        for k, rows in target_rows.items():
            mean_to[k] = self.drug_dist[rows].mean(0)
            sizes[k] = len(rows)
        i, j = np.triu_indices(self.n, k=1)
        between = ((sizes[i] * mean_to[i, j] + sizes[j] * mean_to[j, i])
                   / np.maximum(sizes[i] + sizes[j], 1))
        separation = between - (self_distance[i] + self_distance[j]) / 2
        both = self.drug_in_network[i] & self.drug_in_network[j]
        self.separation = np.where(both, separation.clip(-3, 3), 0).astype(np.float32)
        if self.network_zscore:
            self._build_proximity_z(adjacency, n_genes, device, target_rows)
        if self.compat:
            self._build_jaccard(adjacency, n_genes, device)
        LOG.info("network evidence genes=%s edges=%s targets=%s drugs_in_network=%s "
                 "seconds=%.1f", int(self.in_network.sum()), edges.shape[1] // 2,
                 len(targets), int(self.drug_in_network.sum()), perf_counter() - start)

    def _build_proximity_z(self, adjacency, n_genes, device, target_rows):
        """Degree-matched z-score of drug-disease network proximity.

        Raw proximity rewards well-connected drugs: a drug with many high-degree targets
        sits close to every disease module. Following Cheng et al. (Nat Commun 2019) and
        Guney et al., the observed distance
            d(drug, disease) = mean over disease genes of (distance to the closest target)
        is compared with a reference distribution over random target sets that match the
        drug's targets one-for-one in degree bin, giving
            z = (d_observed - mean_reference) / std_reference,
        so a negative z means the drug is closer to the disease module than its
        connectivity alone would explain. Unlike those papers we randomize only the drug
        side and keep the disease gene set fixed: the reference is then "a degree-matched
        random drug against THIS disease", which is what ranking drugs for one disease
        needs, and it leaves out a disease-side term that is shared by every drug of that
        disease and largely cancels in the ranking anyway.

        The stored feature is -z (higher = closer), clipped, and 0 where it is undefined
        (no in-network disease genes, no in-network targets, or a degenerate reference)."""
        start = perf_counter()
        members = np.flatnonzero(self.in_network)
        degree = np.bincount(adjacency.indices()[0].cpu().numpy(), minlength=n_genes)
        bin_of, bins = degree_bins(degree, members)
        # Flat (drug, target) slots, so each target is replaced by a same-bin gene.
        drugs = np.concatenate([np.full(len(rows), k, dtype=np.int64)
                                for k, rows in sorted(target_rows.items())])
        slots = np.concatenate([rows for _, rows in sorted(target_rows.items())])
        slot_bins = bin_of[slots]
        # One flat pool, so a permutation is a single vectorized draw per slot.
        pool = np.concatenate(bins)
        bin_size = np.array([len(genes) for genes in bins], dtype=np.int64)
        bin_start = np.r_[0, np.cumsum(bin_size)[:-1]]
        if (slot_bins < 0).any():
            raise ValueError("Every drug target must fall in a degree bin")
        slot_start = bin_start[slot_bins]
        slot_count = bin_size[slot_bins]
        distances = torch.as_tensor(
            gene_network_bfs(adjacency, members, n_genes, device), device=device)
        lookup = np.full(n_genes, -1, dtype=np.int64)
        lookup[members] = np.arange(len(members))

        gene_rows, disease_cols, weights = [], [], []
        for d, genes in self.disease_genes.items():
            kept = [g for g in genes if self.in_network[g]]
            if kept:
                gene_rows.extend(kept)
                disease_cols.extend([d] * len(kept))
                weights.extend([1 / len(kept)] * len(kept))
        n_diseases = max(disease_cols) + 1 if disease_cols else 0
        if not gene_rows:
            self.proximity_z = np.zeros((0, self.n), dtype=np.float32)
            self.proximity_rows = 0
            return
        picker = torch.sparse_coo_tensor(
            torch.as_tensor([disease_cols, gene_rows]),
            torch.as_tensor(weights, dtype=torch.float32),
            (n_diseases, n_genes)).coalesce().to(device)

        def observed(columns):
            """Mean over each disease's genes of the given per-gene distances."""
            return torch.sparse.mm(picker, columns)

        drug_dist = torch.as_tensor(self.drug_dist, device=device).float()
        total = observed(drug_dist)                      # (diseases, drugs) observed
        rng = np.random.default_rng(self.network_seed)
        cap = float(MAX_DEPTH + 1)
        chunk = 256
        mean = torch.zeros_like(total)
        sq = torch.zeros_like(total)
        order = np.argsort(drugs, kind="stable")
        bounds = np.searchsorted(drugs[order], np.arange(self.n + 1))
        for _ in range(self.network_permutations):
            # Replace every target with a uniformly random gene from its own degree bin.
            draw = pool[slot_start + rng.integers(slot_count)]
            sampled = torch.full_like(total, cap)
            for lo in range(0, self.n, chunk):
                hi = min(self.n, lo + chunk)
                picked = order[bounds[lo]:bounds[hi]]
                if not len(picked):
                    continue
                columns = distances[:, lookup[draw[picked]]].float()
                local = torch.as_tensor(drugs[picked] - lo, device=device)
                reduced = torch.full((n_genes, hi - lo), cap, device=device)
                reduced.scatter_reduce_(1, local.expand(n_genes, -1), columns,
                                        reduce="amin", include_self=True)
                sampled[:, lo:hi] = observed(reduced)
            mean += sampled
            sq += sampled * sampled
        runs = self.network_permutations
        mean /= runs
        std = (sq / runs - mean * mean).clamp_min(0).sqrt()
        z = torch.where(std > 1e-6, (total - mean) / std.clamp_min(1e-6),
                        torch.zeros_like(total))
        usable = torch.as_tensor(self.drug_in_network, device=device)
        z = torch.where(usable[None, :], z, torch.zeros_like(z))
        self.proximity_z = (-z).clamp(-10, 10).cpu().numpy().astype(np.float32)
        self.proximity_rows = n_diseases
        LOG.info("proximity z-score bins=%s slots=%s permutations=%s diseases=%s "
                 "seconds=%.1f", len(bins), len(slots), runs, n_diseases,
                 perf_counter() - start)

    def _build_jaccard(self, adjacency, n_genes, device):
        """Jaccard of the two drugs' target sets and of their 1-hop network neighborhoods."""
        rows, cols = [], []
        for k, genes in self.drug_genes.items():
            rows += [k] * len(genes)
            cols += list(genes)
        targets = torch.zeros((self.n, n_genes), device=device)
        targets[torch.as_tensor(rows, dtype=torch.int64, device=device),
                torch.as_tensor(cols, dtype=torch.int64, device=device)] = 1
        in_network = torch.as_tensor(self.in_network, device=device)
        network_targets = targets * in_network
        reach = torch.sparse.mm(adjacency, network_targets.T).T
        neighborhood = ((network_targets + reach) > 0).float()
        i, j = torch.triu_indices(self.n, self.n, offset=1, device=device)

        def jaccard(sets):
            inter = sets @ sets.T
            size = sets.sum(1)
            union = size[:, None] + size[None] - inter
            value = torch.where(union > 0, inter / union.clamp_min(1), torch.zeros_like(inter))
            return value[i, j].float().cpu().numpy()

        self.target_jaccard = jaccard(targets)
        self.neighborhood_jaccard = jaccard(neighborhood)

    def _co_support(self, neighbors):
        """Weighted share of neighbor diseases that use both drugs (not as their pair)."""
        if not neighbors:
            return SparseValues({})
        total = sum(weight for _, weight in neighbors)
        ids = np.concatenate([self.co_pairs[d] for d, _ in neighbors])
        weights = np.concatenate([np.full(len(self.co_pairs[d]), w / total, np.float32)
                                  for d, w in neighbors])
        keys, inverse = np.unique(ids, return_inverse=True)
        values = np.bincount(inverse, weights=weights).astype(np.float32)
        result = SparseValues({})
        result.keys, result.values = keys.astype(np.int64), values
        return result

    def _support(self, neighbors):
        result = defaultdict(float)
        total = sum(weight for _, weight in neighbors)
        for disease, weight in neighbors:
            for p in self.train[disease]:
                result[int(p)] += weight / total
        return SparseValues(result)

    def _drug_support(self, neighbors):
        """Share of (weighted) neighbor diseases that use each drug in a combination."""
        result = np.zeros(self.n, dtype=np.float32)
        total = sum(weight for _, weight in neighbors)
        for disease, weight in neighbors:
            result[self.train_drugs[disease]] += weight / total
        return result

    @lru_cache(maxsize=2048)
    def neighbor_sets(self, d):
        direct = [(j, 1 / np.sqrt(1 + self.neighbor_degree[j]))
                  for j in sorted(self.neighbors.get(d, ())) if j != d and j in self.train]
        shared = defaultdict(float)
        for g in self.disease_genes.get(d, ()):
            for j in self.gene_diseases[g]:
                if j != d and j in self.train:
                    shared[j] += self.gene_weight[g]
        gene = [(j, v / (self.disease_weight[d] + self.disease_weight[j] - v))
                for j, v in shared.items()]
        gene.sort(key=lambda x: (-x[1], x[0]))
        return direct, gene[:self.gene_neighbors]

    def neighbor_prototypes(self, d, training_prototypes):
        result = []
        for neighbors in self.neighbor_sets(d):
            if neighbors:
                ids, weights = zip(*neighbors)
                w = training_prototypes.new_tensor(weights)
                prototype = (training_prototypes[list(ids)] * w[:, None]).sum(0)
                result.append(F.normalize(prototype, dim=0))
            else:
                result.append(training_prototypes.new_zeros(training_prototypes.shape[1]))
        return torch.stack(result)

    @lru_cache(maxsize=2048)
    def for_disease(self, d):
        direct, gene = self.neighbor_sets(d)
        norm = self.disease_weight.get(d, 0)
        single = np.zeros(self.n, dtype=np.float32)
        overlap = defaultdict(float)
        for g in self.disease_genes.get(d, ()):
            indices = self.gene_drugs.get(g)
            if indices is None:
                continue
            w = self.gene_weight[g] / norm
            single[indices] += w
            a, b = np.triu_indices(len(indices), k=1)
            for p in pair_id(indices[a], indices[b], self.n):
                overlap[int(p)] += w
        link = np.zeros(self.n, dtype=np.float32)
        link[list(self.disease_drugs.get(d, ()))] = 1
        own_pairs = self.train.get(d, np.empty(0, np.int64))
        row = dict(direct=self._support(direct), gene=self._support(gene), single=single,
                   overlap=SparseValues(overlap), known=bool(norm), link=link,
                   own=SparseValues(dict.fromkeys(own_pairs.tolist(), 1.0)))
        row["context"] = np.array([bool(self.disease_drugs.get(d)),
                                   np.log1p(len(self.disease_genes.get(d, ()))),
                                   np.log1p(len(direct)), np.log1p(len(gene))],
                                  dtype=np.float32)
        if self.drug:
            count = self.drug_count.copy()
            if d in self.train_drugs:
                count[self.train_drugs[d]] -= 1
            row["drug_direct"] = self._drug_support(direct) if direct else np.zeros_like(count)
            row["drug_gene"] = self._drug_support(gene) if gene else np.zeros_like(count)
            row["drug_count"] = np.log1p(count)
        if self.network:
            genes = [g for g in self.disease_genes.get(d, ()) if self.in_network[g]]
            proximity = np.zeros(self.n, dtype=np.float32)
            if genes:
                if self.network_zscore:
                    proximity = (self.proximity_z[d] if d < self.proximity_rows
                                 else np.zeros(self.n, dtype=np.float32))
                else:
                    closest = self.drug_dist[genes].mean(0, dtype=np.float32)
                    proximity = np.where(self.drug_in_network, np.exp(-closest), 0)
            row["proximity"] = proximity.astype(np.float32)
            row["network_known"] = bool(genes)
        if self.compat:
            row["co_direct"] = self._co_support(direct)
            row["co_gene"] = self._co_support(gene)
            row["own_co"] = SparseValues(dict.fromkeys(
                self.co_pairs.get(d, np.empty(0, np.int64)).tolist(), 1.0))
        return row

    def _on_device(self, name, value, device):
        key = (name, str(device))
        if key not in self._device_cache:
            self._device_cache[key] = torch.as_tensor(value, device=device)
        return self._device_cache[key]

    def batch(self, diseases, device, pair_dropout=0.0, seed=0):
        """pair_dropout hides exact-pair evidence (pair support and pair count) for a
        hashed share of pairs, so training positives also look like unseen pairs."""
        shared = dict(drug_known=self._on_device("drug_known", self.has_drug_gene, device))
        if self.compat:
            for name in ("co_count", "target_jaccard", "neighborhood_jaccard"):
                shared[name] = self._on_device(name, getattr(self, name), device)
        if self.extra:
            shared["pair_count"] = self._on_device("pair_count", self.pair_count, device)
        if self.network:
            shared["separation"] = self._on_device("separation", self.separation, device)
            shared["drug_in_network"] = self._on_device("drug_in_network",
                                                        self.drug_in_network, device)
        return EvidenceBatch([self.for_disease(int(d)) for d in diseases], device,
                             self.extra, self.drug, self.network, shared,
                             compat=self.compat, version=self.version,
                             pair_dropout=pair_dropout, seed=seed)


class EvidenceBatch:
    def __init__(self, rows, device, extra, drug, network, shared, compat=False, version=1,
                 pair_dropout=0.0, seed=0):
        if not rows:
            raise ValueError("Evidence batch requires at least one disease")
        self.rows, self.device = rows, device
        self.extra, self.drug, self.network = extra, drug, network
        self.compat, self.version = compat, version
        self.pair_dropout, self.seed = pair_dropout, seed
        self.shared = shared

        def stack(name):
            return torch.as_tensor(np.stack([row[name] for row in rows]), device=device)

        self.single = stack("single")
        self.known = torch.as_tensor([row["known"] for row in rows], device=device)
        self.context = stack("context")
        if extra:
            self.link = stack("link")
        if drug:
            self.drug_direct = stack("drug_direct")
            self.drug_gene = stack("drug_gene")
            self.drug_count = stack("drug_count")
        if network:
            self.proximity = stack("proximity")
            self.network_known = torch.as_tensor([row["network_known"] for row in rows],
                                                 device=device)

    def block(self, start, stop, i, j):
        """Features of one pair block, shaped (diseases, pairs, features)."""
        width = stop - start
        names = ("direct", "gene", "overlap") + (("own",) if self.extra else ())
        if self.compat:
            names += ("co_direct", "co_gene", "own_co")
        indices, values = [], []
        for d, row in enumerate(self.rows):
            for channel, name in enumerate(names):
                k, v = row[name].block(start, stop)
                if len(k):
                    indices.append((channel * len(self.rows) + d) * width + k)
                    values.append(v)
        terms = self.single.new_zeros((len(names), len(self.rows), width))
        if indices:
            terms.view(-1)[torch.as_tensor(np.concatenate(indices), device=self.device)] = (
                torch.as_tensor(np.concatenate(values), device=self.device))
        a, b = self.single[:, i], self.single[:, j]
        cover = (a + b - terms[2]).clamp(0, 1)
        gain = (cover - torch.maximum(a, b)).clamp(0, 1)
        drug_known = self.shared["drug_known"]
        known = self.known[:, None] & drug_known[i] & drug_known[j]
        keep = 1.0
        if self.pair_dropout:
            keep = (~hashed_mask(start, stop, self.seed, self.pair_dropout, self.device)).float()
        features = [terms[0] * keep, terms[1] * keep, cover, gain, known.float()]
        if self.extra:
            la, lb = self.link[:, i], self.link[:, j]
            count = (self.shared["pair_count"][start:stop] - terms[3]).clamp_min(0).log1p()
            features += [la + lb, la * lb, count * keep]
        if self.drug:
            for table in (self.drug_direct, self.drug_gene):
                si, sj = table[:, i], table[:, j]
                features += [si + sj, si * sj, torch.minimum(si, sj)]
            ci, cj = self.drug_count[:, i], self.drug_count[:, j]
            features += [ci + cj, ci * cj]
        if self.network:
            pi, pj = self.proximity[:, i], self.proximity[:, j]
            in_net = self.shared["drug_in_network"]
            both = self.network_known[:, None] & in_net[i] & in_net[j]
            separation = self.shared["separation"][start:stop].expand(len(self.rows), -1)
            features += [pi + pj, pi * pj, separation * both]
            if self.version == 1:
                features.append(both.float())
        if self.compat:
            co = (self.shared["co_count"][start:stop] - terms[names.index("own_co")])
            width_rows = len(self.rows)
            features += [terms[names.index("co_direct")], terms[names.index("co_gene")],
                         co.clamp_min(0).log1p(),
                         self.shared["target_jaccard"][start:stop].expand(width_rows, -1),
                         self.shared["neighborhood_jaccard"][start:stop].expand(width_rows, -1)]
        return torch.stack(features, dim=-1)
