"""Explain the score of one (disease, drug pair) prediction.

Three layers, from exact to approximate:

1. Score decomposition (exact). The final score is
       coarse_weight * (S2(d, a) + S2(d, b))           coarse
     + pair_base + attention + residual + soft          interaction (embedding part)
     + sum_k gated_weight_k * feature_k                 evidence (linear part)
     + fusion MLP residual                              non-linear rest
   Every additive term is reported, and the sum is checked against the score the
   trainer ranks with. Each evidence feature also gets an occlusion effect: the score
   change when that feature alone is set to 0, which includes its effect through
   the fusion MLP.

2. Evidence paths (exact). Every evidence feature is computed from concrete KG facts
   and training labels; those are listed as paths, e.g.
       disease -COMORBIDITY- neighbor disease =[train combination]=> (a, b)
       drug -DRUG_GENE- target -GENE_GENE- ... - gene -DISEASE_GENE- disease

3. Embedding attribution (approximate, optional). The KG encoder has no explicit
   paths. The encoder is re-run on the exact 2-hop computation subgraph of the three
   entities with a weight on every edge; the gradient of the score ranks KG facts
   (a forward edge and its inverse together), and the top ones are verified by
   actually removing them. Set-encoder neighbor tokens are scored by masking each.
"""

from collections import defaultdict, deque

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from data import pair_id
from evidence import MAX_DEPTH


def feature_names(evidence):
    names = ["pair_support_comorbid_neighbors", "pair_support_gene_neighbors",
             "gene_coverage", "complementary_gain", "targets_known"]
    if evidence.extra:
        names += ["kg_drug_disease_links", "kg_both_drugs_linked", "log_pair_train_count"]
    if evidence.drug:
        for kind in ("comorbid", "gene"):
            names += [f"drug_support_{kind}_sum", f"drug_support_{kind}_product",
                      f"drug_support_{kind}_min"]
        names += ["log_drug_train_count_sum", "log_drug_train_count_product"]
    if evidence.network:
        names += ["network_proximity_sum", "network_proximity_product", "target_separation"]
        if evidence.version == 1:
            names.append("both_in_network")
    if evidence.compat:
        names += ["co_usage_comorbid_neighbors", "co_usage_gene_neighbors",
                  "log_co_usage_count", "target_jaccard", "neighborhood_jaccard"]
    return names


class Explainer:
    def __init__(self, data, model, trainer, evidence, names=None):
        self.data, self.model, self.trainer, self.ev = data, model, trainer, evidence
        self.device = trainer.device
        self.names = names or {}
        self.feature_names = feature_names(evidence)
        self._gene_adjacency = None

    # ------------------------------------------------------------------ naming
    def node(self, global_id):
        """(type, id, name) of a global node id."""
        for kind in reversed(self.data.types):
            start = self.data.offset[kind]
            if global_id >= start:
                ident = self.data.ids[kind][global_id - start]
                return kind, ident, self.names.get(ident, "")
        raise KeyError(global_id)

    def label(self, kind, local_id):
        ident = self.data.ids[kind][local_id]
        name = self.names.get(ident, "")
        return f"{ident} ({name})" if name else ident

    def relation_name(self, rel):
        base = len(self.data.relations)
        return self.data.relations[rel % base] + ("^-1" if rel >= base else "")

    # ---------------------------------------------------------- score function
    def score_parts(self, d, a, b, e_d, e_a, e_b, features=None, context=None):
        """Additive parts of the final score from the three entity embeddings."""
        m = self.model
        coarse_a, coarse_b = m.single(e_d, e_a), m.single(e_d, e_b)
        z = m.pair(e_a, e_b)
        base = m.pair_bias(z).squeeze(-1)
        ctx = m.fine_context(e_d[None], torch.stack((e_a, e_b)),
                             self.trainer.prototypes_for([d]))
        zero = base.new_zeros(())
        attention = residual = soft = zero
        rest = list(ctx)
        if m.interaction == "cross-attention":
            logits, values, *rest = ctx
            attention = m.mix_drugs(logits[0, 0], logits[0, 1], values[0, 0], values[0, 1])
        if m.interaction == "dot" or m.pair_residual_dim:
            residual = rest[0][0] @ z
        if m.soft_neighbors:
            soft = (rest[-1][0] @ z) / z.norm().clamp_min(1e-12)
        coarse = coarse_a + coarse_b
        interaction = base + attention + residual + soft
        if features is None:
            features, context = self.features(d, a, b)
        total = m.combine(coarse.reshape(1, 1), interaction.reshape(1, 1),
                          features, context).reshape(())
        weights = self.feature_weights(context)
        evidence = (features[0, 0] * weights).sum()
        return dict(total=total, coarse_weight=m.coarse_weight, coarse_a=coarse_a,
                    coarse_b=coarse_b, pair_base=base, attention=attention,
                    residual=residual, soft_neighbors=soft, interaction=interaction,
                    evidence=evidence,
                    mlp=total - m.coarse_weight * coarse - interaction - evidence)

    def feature_weights(self, context):
        m = self.model
        if m.fusion == "linear":
            return m.evidence_weight
        return (m.evidence_weight * 2 * m.evidence_gate(context).sigmoid())[0]

    @torch.no_grad()
    def features(self, d, a, b):
        p = int(pair_id(a, b, self.data.n_drugs))
        batch = self.ev.batch([d], self.device)
        i = torch.tensor([a], device=self.device)
        j = torch.tensor([b], device=self.device)
        return batch.block(p, p + 1, i, j), batch.context

    # ------------------------------------------------------- 1. decomposition
    @torch.no_grad()
    def decompose(self, d, a, b):
        t = self.trainer
        features, context = self.features(d, a, b)
        parts = self.score_parts(d, a, b, t.diseases[d], t.drugs[a], t.drugs[b],
                                 features, context)
        p = int(pair_id(a, b, self.data.n_drugs))
        scores = t.all_scores([d])[0]
        reference = float(scores[p])
        weights = self.feature_weights(context)
        rows = []
        coarse = parts["coarse_a"] + parts["coarse_b"]
        for k, name in enumerate(self.feature_names):
            occluded = features.clone()
            occluded[0, 0, k] = 0
            score = self.model.combine(coarse.reshape(1, 1),
                                       parts["interaction"].reshape(1, 1),
                                       occluded, context).reshape(())
            rows.append({"feature": name, "value": float(features[0, 0, k]),
                         "weight": float(weights[k]),
                         "linear_contribution": float(features[0, 0, k] * weights[k]),
                         "occlusion_effect": float(parts["total"] - score)})
        cw = float(parts["coarse_weight"])
        result = {
            "score": float(parts["total"]),
            "score_check": reference,
            "ranks": self.ranks(d, p, scores),
            "parts": {
                "coarse_drug_a": cw * float(parts["coarse_a"]),
                "coarse_drug_b": cw * float(parts["coarse_b"]),
                "pair_base": float(parts["pair_base"]),
                "attention": float(parts["attention"]),
                "pair_residual": float(parts["residual"]),
                "soft_neighbors": float(parts["soft_neighbors"]),
                "evidence_linear": float(parts["evidence"]),
                "fusion_mlp": float(parts["mlp"]),
            },
            "features": sorted(rows, key=lambda r: -abs(r["occlusion_effect"])),
        }
        return result

    def ranks(self, d, p, scores):
        """1-based rank of pair p in d's full space, ties broken by pair id."""
        n = self.data.n_pairs
        ids = torch.arange(n, device=self.device)
        s = scores[p]
        own = self.trainer.train_known.get(d, set())
        seen = torch.zeros(n, dtype=torch.bool, device=self.device)
        seen[self.trainer.tensor(np.asarray(self.data.train_pairs, dtype=np.int64))] = True
        above = (scores > s) | ((scores == s) & (ids < p))
        keep_own = torch.ones(n, dtype=torch.bool, device=self.device)
        if own:
            keep_own[self.trainer.tensor(np.fromiter(own, dtype=np.int64))] = False
        return {"all_pairs": int(above.sum()) + 1,
                "without_own_training_pairs": int((above & keep_own).sum()) + 1,
                "without_any_training_pair": int((above & ~seen).sum()) + 1,
                "candidates": n}

    # ------------------------------------------------------- 2. evidence paths
    def evidence_paths(self, d, a, b, top=10):
        ev, n = self.ev, self.data.n_drugs
        p = int(pair_id(a, b, n))
        dis = lambda x: self.label("disease", x)
        drug = lambda x: self.label("drug", x)
        gene_id = lambda g: self.data.ids["gene"][g]
        out = {}
        direct, gene_neighbors = ev.neighbor_sets(d)

        def combos_with(disease, drugs):
            pairs = ev.train[disease]
            rows = []
            for q in pairs.tolist():
                x, y = self.trainer.i[q].item(), self.trainer.j[q].item()
                if set(drugs) & {x, y}:
                    rows.append(f"{drug(x)} + {drug(y)}")
            return rows

        def shared_genes(x, y):
            return sorted(gene_id(g) for g in
                          ev.disease_genes.get(x, set()) & ev.disease_genes.get(y, set()))

        for key, neighbors, relation in (("comorbid", direct, "COMORBIDITY"),
                                         ("gene", gene_neighbors, "shared DISEASE_GENE")):
            total = sum(w for _, w in neighbors) or 1.0
            pair_rows, drug_rows, co_rows = [], [], []
            for other, w in neighbors:
                share = w / total
                via = (f"{dis(d)} -{relation}- {dis(other)}" if key == "comorbid" else
                       f"{dis(d)} -[{', '.join(shared_genes(d, other)[:5])}]- {dis(other)}")
                used = set(ev.train_drugs.get(other, np.empty(0, np.int64)).tolist())
                if p in set(ev.train[other].tolist()):
                    pair_rows.append({"share": share,
                                      "path": f"{via} =train combo=> {drug(a)} + {drug(b)}"})
                hit = [x for x in (a, b) if x in used]
                if hit:
                    drug_rows.append({"share": share, "drugs": [drug(x) for x in hit],
                                      "path": f"{via} =uses in combos=> "
                                              + "; ".join(combos_with(other, hit)[:3])})
                if ev.compat and a in used and b in used and p not in set(ev.train[other].tolist()):
                    co_rows.append({"share": share,
                                    "path": f"{via} =uses both, not as a pair=> "
                                            + "; ".join(combos_with(other, (a, b))[:4])})
            out[f"pair_support_{key}_neighbors"] = sorted(pair_rows, key=lambda r: -r["share"])[:top]
            out[f"drug_support_{key}_neighbors"] = sorted(drug_rows, key=lambda r: -r["share"])[:top]
            if ev.compat:
                out[f"co_usage_{key}_neighbors"] = sorted(co_rows, key=lambda r: -r["share"])[:top]
        out["neighbor_counts"] = {"comorbid": len(direct), "gene": len(gene_neighbors)}

        # Gene coverage: disease genes hit by either drug's targets.
        genes_d = ev.disease_genes.get(d, set())
        norm = ev.disease_weight.get(d, 0) or 1.0
        hits = []
        for g in genes_d:
            by = [x for x in (a, b) if g in ev.drug_genes.get(x, set())]
            if by:
                hits.append({"weight": ev.gene_weight[g] / norm, "gene": gene_id(g),
                             "path": f"{' & '.join(drug(x) for x in by)} -DRUG_GENE- "
                                     f"{gene_id(g)} -DISEASE_GENE- {dis(d)}"})
        out["gene_coverage"] = sorted(hits, key=lambda r: -r["weight"])[:top]

        if ev.extra:
            linked = ev.disease_drugs.get(d, set())
            out["kg_drug_disease_links"] = [f"{drug(x)} -DRUG_DISEASE- {dis(d)}"
                                            for x in (a, b) if x in linked]
            others = [x for x, pairs in ev.train.items()
                      if x != d and p in set(pairs.tolist())]
            out["pair_train_diseases"] = [dis(x) for x in sorted(others)[:top]]
            out["pair_train_count"] = len(others)
        if ev.drug:
            counts = {}
            for x in (a, b):
                counts[drug(x)] = sum(1 for o, used in ev.train_drugs.items()
                                      if o != d and x in set(used.tolist()))
            out["drug_train_disease_counts"] = counts
        if ev.network:
            out["network"] = self.network_paths(d, a, b, top=min(top, 5))
        if ev.compat:
            others = [x for x, pairs in ev.co_pairs.items() if x != d and p in set(pairs.tolist())]
            out["co_usage_diseases"] = [dis(x) for x in sorted(others)[:top]]
            ta, tb = ev.drug_genes.get(a, set()), ev.drug_genes.get(b, set())
            out["shared_targets"] = sorted(gene_id(g) for g in ta & tb)
        return out

    def gene_adjacency(self):
        if self._gene_adjacency is None:
            offset, n_genes = self.data.offset["gene"], len(self.data.ids["gene"])
            adjacency = defaultdict(set)
            for _, direction, edge in self.data.edges:
                if direction:
                    continue
                local = edge - offset
                keep = ((local >= 0) & (local < n_genes)).all(0) & (local[0] != local[1])
                for x, y in local[:, keep].T.tolist():
                    adjacency[x].add(y)
                    adjacency[y].add(x)
            self._gene_adjacency = adjacency
        return self._gene_adjacency

    def network_paths(self, d, a, b, top=5):
        """Shortest gene-network paths from each drug's targets to the disease genes."""
        ev = self.ev
        adjacency = self.gene_adjacency()
        gene_id = lambda g: self.data.ids["gene"][g]
        disease_genes = [g for g in ev.disease_genes.get(d, ()) if ev.in_network[g]]
        result = {"disease_genes_in_network": len(disease_genes)}
        if ev.network_zscore and d < getattr(ev, "proximity_rows", 0):
            result["proximity_minus_z"] = {self.label("drug", x): float(ev.proximity_z[d, x])
                                           for x in (a, b)}
        elif disease_genes:
            closest = ev.drug_dist[disease_genes].mean(0, dtype=np.float32)
            result["proximity_exp_minus_distance"] = {
                self.label("drug", x): float(np.exp(-closest[x])) if ev.drug_in_network[x]
                else 0.0 for x in (a, b)}
        p = int(pair_id(a, b, self.data.n_drugs))
        result["target_separation"] = float(ev.separation[p])
        for x in (a, b):
            targets = [g for g in ev.drug_genes.get(x, ()) if ev.in_network[g]]
            entry = {"targets_in_network": len(targets)}
            if targets and disease_genes:
                parent = {g: None for g in targets}
                depth = {g: 0 for g in targets}
                queue = deque(targets)
                wanted = set(disease_genes)
                while queue:
                    g = queue.popleft()
                    if depth[g] >= MAX_DEPTH:
                        continue
                    for h in adjacency.get(g, ()):
                        if h not in depth:
                            depth[h], parent[h] = depth[g] + 1, g
                            queue.append(h)
                reach = [(depth.get(g, MAX_DEPTH + 1), gene_id(g), g) for g in disease_genes]
                entry["mean_closest_distance"] = float(np.mean([r[0] for r in reach]))
                paths = []
                for dist, _, g in sorted(reach)[:top]:
                    if dist > MAX_DEPTH:
                        break
                    chain, node = [], g
                    while node is not None:
                        chain.append(gene_id(node))
                        node = parent[node]
                    chain.reverse()
                    paths.append({"distance": dist, "path":
                                  f"{self.label('drug', x)} -DRUG_GENE- "
                                  + " -GENE_GENE- ".join(chain)
                                  + f" -DISEASE_GENE- {self.label('disease', d)}"})
                entry["closest_paths"] = paths
            result[self.label("drug", x)] = entry
        return result

    # ------------------------------------------------ 3. embedding attribution
    # Each GraphLayer propagates two hops: messages build a mid representation, and
    # its gated attention then reads the mid representation of the in-neighbors. So
    # the output of L layers at the query entities depends on edges up to 2L - 1 hops
    # away. `_plan` restricts every stage to the destinations it must get right
    # (exact), and only the edges into the query entities and their direct neighbors
    # carry a differentiable weight; every other edge is a constant.

    def _plan(self, targets):
        edges = self.trainer.edges
        hops = [torch.tensor(sorted(targets), device=self.device)]
        for _ in range(2 * len(self.model.graph)):
            cur = hops[-1]
            nxt = torch.cat([index[0][torch.isin(index[1], cur)] for _, _, index in edges] + [cur])
            hops.append(torch.unique(nxt))
        candidates, lookup = [], []
        for _, _, index in edges:
            cand = torch.isin(index[1], hops[1])
            idx = torch.full((index.shape[1],), -1, dtype=torch.long, device=self.device)
            idx[cand] = torch.arange(int(cand.sum()), device=self.device)
            candidates.append(cand)
            lookup.append(idx)

        def stage(level):
            items = []
            for k, (rel, direction, index) in enumerate(edges):
                inside = torch.isin(index[1], hops[level])
                for weighted in (False, True):
                    sel = inside & (candidates[k] if weighted else ~candidates[k])
                    if sel.any():
                        items.append((rel, direction, index[:, sel], k,
                                      lookup[k][sel] if weighted else None))
            return items

        layers = len(self.model.graph)
        stages = []
        for depth in range(layers):           # depth 0 = the first (bottom) layer
            out_level = 2 * (layers - 1 - depth)
            stages.append((stage(out_level + 1), stage(out_level)))
        return stages, candidates

    def _layer(self, layer, x, agg_items, ctx_items, weights, chunk=65536):
        corr = layer.composition == "corr"
        node_fft = torch.fft.rfft(x) if corr else None
        relation_fft = torch.fft.rfft(layer.relations) if corr else None
        aggregate = [torch.zeros_like(x), torch.zeros_like(x)]
        for rel, direction, index, k, idx in agg_items:
            for lo in range(0, index.shape[1], chunk):
                src, dst = index[:, lo:lo + chunk]
                if corr:
                    message = torch.fft.irfft(node_fft[src].conj() * relation_fft[rel],
                                              n=x.shape[-1])
                else:
                    message = x[src] * layer.relations[rel]
                if idx is not None:
                    message = message * weights[k][idx[lo:lo + chunk]][:, None]
                aggregate[direction] = aggregate[direction].index_add(0, dst, message)
        x = F.gelu(layer.norm(layer.self_loop(x) + layer.direction[0](aggregate[0])
                              + layer.direction[1](aggregate[1])))
        value = layer.value(x)
        keys = layer.relation_key(layer.relations)

        def part(x, value, w, src, dst, rel):
            features = torch.cat((x[dst], x[src] * keys[rel]), dim=-1)
            gate = layer.gate(F.leaky_relu(features, 0.2)).sigmoid()
            message = value[src] * gate
            if w is not None:
                message = message * w[:, None]
            return torch.zeros_like(x).index_add(0, dst, message)

        context = torch.zeros_like(x)
        for rel, _, index, k, idx in ctx_items:
            for lo in range(0, index.shape[1], chunk):
                src, dst = index[:, lo:lo + chunk]
                w = None if idx is None else weights[k][idx[lo:lo + chunk]]
                if torch.is_grad_enabled() and x.requires_grad:
                    context = context + checkpoint(part, x, value, w, src, dst, rel,
                                                   use_reentrant=False)
                else:
                    context = context + part(x, value, w, src, dst, rel)
        return layer.attention_norm(x + context)

    def _graph_targets(self, stages, weights, targets):
        """Encoder output (message passing + initial embedding) at the targets."""
        initial = torch.cat([table.weight for table in self.model.embeddings], dim=0)
        x = initial
        for layer, (agg_items, ctx_items) in zip(self.model.graph, stages):
            x = self._layer(layer, x, agg_items, ctx_items, weights)
        return [x[g] + initial[g] for g in targets], initial

    def _with_sets(self, graph_out, initial, targets, token_masks=None):
        m = self.model
        out = []
        for e, g in zip(graph_out, targets):
            if m.set_encoder is not None and g < len(m.set_token_ids):
                mask = m.set_mask[g:g + 1]
                if token_masks and g in token_masks:
                    mask = token_masks[g]
                e = e + m.set_encoder(initial[g:g + 1], initial[m.set_token_ids[g:g + 1]],
                                      m.set_slot_ids[g:g + 1], mask)[0]
            out.append(e)
        return out

    def embedding_attribution(self, d, a, b, top_facts=20, top_paths=10, verify=True):
        m = self.model
        m.eval()
        g_d = self.data.offset["disease"] + d
        g_a, g_b = self.data.offset["drug"] + a, self.data.offset["drug"] + b
        targets = (g_d, g_a, g_b)
        stages, candidates = self._plan(targets)
        sizes = [int(c.sum()) for c in candidates]
        features, context = self.features(d, a, b)

        def score(weights, token_masks=None, graph_out=None):
            if graph_out is None:
                graph_out, initial = self._graph_targets(stages, weights, targets)
            else:
                graph_out, initial = graph_out
            e_d, e_a, e_b = self._with_sets(graph_out, initial, targets, token_masks)
            return self.score_parts(d, a, b, e_d, e_a, e_b, features, context)["total"]

        flags = [p.requires_grad for p in m.parameters()]
        m.requires_grad_(False)
        try:
            weights = [torch.ones(n, device=self.device, requires_grad=True) for n in sizes]
            full = score(weights)
            full.backward()
        finally:
            for p, flag in zip(m.parameters(), flags):
                p.requires_grad_(flag)
        base = float(full)
        # Merge a forward edge and its inverse into one KG fact.
        n_rel = len(self.data.relations)
        facts = defaultdict(lambda: {"grad": 0.0, "slots": []})
        for k, (rel, direction, index) in enumerate(self.trainer.edges):
            if not sizes[k]:
                continue
            grad = weights[k].grad.detach().cpu().numpy()
            src, dst = index[:, candidates[k]].cpu().numpy()
            for e in np.flatnonzero(grad):
                head, tail = (src[e], dst[e]) if direction == 0 else (dst[e], src[e])
                key = (rel % n_rel, int(head), int(tail))
                facts[key]["grad"] += float(grad[e])
                facts[key]["slots"].append((k, int(e)))
        ranked = sorted(facts.items(), key=lambda kv: -abs(kv[1]["grad"]))
        rows = []
        with torch.no_grad():
            for (rel, head, tail), info in ranked[:max(top_facts, 0)]:
                row = {"fact": self.fact_text(rel, head, tail),
                       "gradient_estimate": -info["grad"], "head": head, "tail": tail}
                if verify:
                    ablated = [w.detach().clone() for w in weights]
                    for k, e in info["slots"]:
                        ablated[k][e] = 0
                    row["removal_effect"] = float(score(ablated)) - base
                rows.append(row)
        if verify:
            rows.sort(key=lambda r: -abs(r["removal_effect"]))
        # Paths of up to two facts ending at a query entity.
        effect = {(r["head"], r["tail"]): r.get("removal_effect", r["gradient_estimate"])
                  for r in rows}
        pool = {(h, t): -info["grad"] for (_, h, t), info in ranked[:300]}
        pool.update(effect)
        touching = defaultdict(list)
        for (h, t), v in pool.items():
            touching[h].append((t, v))
            touching[t].append((h, v))
        paths = []
        for target in targets:
            for mid, v1 in touching.get(target, []):
                paths.append((abs(v1), v1, [target, mid]))
                for far, v2 in touching.get(mid, []):
                    if far not in (target, mid):
                        paths.append((abs(v1) + abs(v2), v1 + v2, [target, mid, far]))
        paths.sort(key=lambda x: -x[0])
        seen, path_rows = set(), []
        for _, value, nodes in paths:
            if tuple(nodes) in seen:
                continue
            seen.add(tuple(nodes))
            path_rows.append({"estimated_effect": value,
                              "path": " — ".join(self.node_text(g) for g in nodes)})
            if len(path_rows) >= top_paths:
                break
        with torch.no_grad():
            ones = [torch.ones(n, device=self.device) for n in sizes]
            graph_out = self._graph_targets(stages, ones, targets)
            tokens = self.token_attribution(targets, lambda masks: score(None, masks, graph_out),
                                            base)
        for r in rows:
            r.pop("head"), r.pop("tail")
        return {"weighted_facts": len(facts), "score_with_edge_weights": base,
                "facts": rows, "paths": path_rows, "set_encoder_tokens": tokens,
                "note": "Facts are KG edges into the query entities or their direct "
                        "neighbors (a forward edge and its inverse together); the rest "
                        "of the graph is held fixed. removal_effect = exact score change "
                        "when the fact is deleted; gradient_estimate = its first-order "
                        "estimate. Path effects add the effects of their facts."}

    @torch.no_grad()
    def token_attribution(self, targets, score, base, top=8):
        m = self.model
        if m.set_encoder is None:
            return {}
        result = {}
        for g in targets:
            if g >= len(m.set_token_ids):
                continue
            mask = m.set_mask[g:g + 1]
            rows = []
            for k in torch.nonzero(mask[0]).flatten().tolist():
                masked = mask.clone()
                masked[0, k] = False
                rel = int(m.set_slot_ids[g, k])
                rows.append({"token": f"{self.relation_name(rel)} "
                                      f"{self.node_text(int(m.set_token_ids[g, k]))}",
                             "removal_effect": float(score({g: masked})) - base})
            rows.sort(key=lambda r: -abs(r["removal_effect"]))
            result[self.node_text(g)] = rows[:top]
        return result

    def node_text(self, g):
        kind, ident, name = self.node(g)
        return f"{kind}:{ident}" + (f" ({name})" if name else "")

    def fact_text(self, rel, head, tail):
        return f"{self.node_text(head)} -{self.data.relations[rel]}-> {self.node_text(tail)}"
