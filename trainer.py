"""Sampled pretraining and exact, blockwise full-space fine-tuning."""

import csv
import logging
from collections import defaultdict

import numpy as np
import torch
from torch.nn import functional as F

from data import pair_id

LOG = logging.getLogger(__name__)


def chunks(length, size):
    for start in range(0, length, size):
        yield start, min(length, start + size)


class Trainer:
    def __init__(self, data, model, evidence, args, device):
        self.data, self.model, self.evidence = data, model, evidence
        self.args, self.device = args, device
        self.edges = [(rel, direction, self.tensor(index))
                      for rel, direction, index in data.edges]
        # Directed node-pair keys of every message edge, for target-edge masking.
        self.node_count = sum(len(ids) for ids in data.ids.values())
        self.edge_keys = [index[0] * self.node_count + index[1] for _, _, index in data.edges]
        self.i, self.j = torch.triu_indices(data.n_drugs, data.n_drugs, offset=1,
                                            device=device)
        self.rng = np.random.default_rng(args.seed)
        self.train_known = {d: set(pairs.tolist())
                            for d, pairs in data.by_disease["train"].items()}
        self.pair_known = set(data.train_pairs.tolist())
        # Softmax targets per training disease. Positives whose pair occurs in no other
        # training disease (novel under leave-one-out) get `novel_weight` times the mass.
        self.positive_targets = {}
        for d, pairs in data.by_disease["train"].items():
            novel = evidence.pair_count[pairs] <= 1
            weight = np.where(novel, args.novel_weight, 1.0)
            self.positive_targets[d] = (weight / weight.sum()).astype(np.float32)
        # --- drug-pair task: rank diseases for a fixed pair -----------------------
        self.task = getattr(args, "task", "disease")
        self.pair_train_known = {p: set(diseases.tolist())
                                 for p, diseases in data.by_pair["train"].items()}
        self.disease_known = set().union(*self.pair_train_known.values()) \
            if self.pair_train_known else set()
        if self.task == "drug":
            which = getattr(args, "disease_candidates", "labeled")
            self.candidates = (data.label_diseases if which == "labeled"
                               else np.arange(len(data.ids["disease"]), dtype=np.int64))
            # Position of each candidate disease inside the score vector.
            self.candidate_slot = np.full(len(data.ids["disease"]), -1, dtype=np.int64)
            self.candidate_slot[self.candidates] = np.arange(len(self.candidates))
            # Mirror of positive_targets: a positive is "novel" when its disease carries
            # at most one training pair, the same rarity test applied to the other axis.
            per_disease = np.zeros(len(data.ids["disease"]), dtype=np.float32)
            for d, pairs in data.by_disease["train"].items():
                per_disease[d] = len(pairs)
            self.pair_targets = {}
            for p, diseases in data.by_pair["train"].items():
                novel = per_disease[diseases] <= 1
                weight = np.where(novel, args.novel_weight, 1.0)
                self.pair_targets[p] = (weight / weight.sum()).astype(np.float32)

    def tensor(self, value):
        return torch.as_tensor(value, device=self.device)

    def _pretrain_negative_pairs(self, batch_size):
        """Sample only for the disease-independent drug-pair pretraining task."""
        n = self.data.n_drugs
        count = self.args.negatives
        output = np.empty((batch_size, count, 2), dtype=np.int64)
        for row in range(batch_size):
            negatives = []
            for _ in range(12):
                draws = self.rng.integers(n, size=(max(8, 3 * (count - len(negatives))), 2))
                draws.sort(axis=1)
                negatives.extend((a, b) for a, b in draws
                                 if a < b and pair_id(a, b, n) not in self.pair_known)
                if len(negatives) >= count:
                    break
            while len(negatives) < count:
                a, b = sorted(self.rng.choice(n, size=2, replace=False))
                if pair_id(a, b, n) not in self.pair_known:
                    negatives.append((a, b))
            output[row] = negatives[:count]
        return output

    def _fold_inputs(self, rows):
        """Hide both orientations before message passing or neighbor selection."""
        drug = rows[:, 0] + self.data.offset["drug"]
        disease = rows[:, 1] + self.data.offset["disease"]
        hidden = np.concatenate((drug * self.node_count + disease,
                                 disease * self.node_count + drug))
        # Filter on the host where neighbor selection runs. Reuse device tensors
        # for unchanged relations instead of transferring the entire KG per fold.
        visible, edges = [], []
        for (rel, direction, index), keys, original in zip(
                self.data.edges, self.edge_keys, self.edges):
            keep = ~np.isin(keys, hidden)
            if keep.all():
                visible.append((rel, direction, index))
                edges.append(original)
            else:
                filtered = index[:, keep]
                visible.append((rel, direction, filtered))
                edges.append((rel, direction, self.tensor(filtered)))
        set_inputs = None
        if self.model.set_encoder is not None:
            arrays = self.data.set_inputs(self.model.set_token_ids.shape[1], edges=visible)
            set_inputs = tuple(self.tensor(x) for x in arrays)
        return edges, set_inputs

    def _encode(self):
        self.model.eval()
        with torch.no_grad():
            return self.model.encode(self.edges)

    def pretrain(self, phase, epochs):
        if not epochs:
            return
        if phase == 1:
            rows = np.asarray(sorted(self.data.roles["drug_disease_positive"]),
                              dtype=np.int64).reshape(-1, 2)
            if not len(rows):
                LOG.info("Phase 1 skipped because there are no configured positive KG edges")
                return
            known = defaultdict(set)
            for i, d in rows:
                known[d].add(i)
            available = {d: np.setdiff1d(np.arange(self.data.n_drugs), list(indices))
                         for d, indices in known.items()}
            rows = rows[[bool(len(available[d])) for d in rows[:, 1]]]
            head = self.model.s2
        else:
            _, unique = np.unique(self.data.splits["train"][:, 1:], axis=0, return_index=True)
            rows = self.data.splits["train"][unique]
            if len(self.pair_known) == self.data.n_pairs:
                LOG.info("Phase 2 skipped because every pair is a known positive")
                return
            head = torch.nn.ModuleList((self.model.pair_encoder, self.model.pair_bias))
        if not len(rows):
            return

        def loss_for(batch, drugs, diseases):
            if phase == 1:
                i, d = batch.T
                neg_i = np.stack([self.rng.choice(available[x], self.args.negatives) for x in d])
                e_d, e_i = diseases[self.tensor(d)], drugs[self.tensor(i)]
                pos = self.model.single(e_d, e_i)
                neg = self.model.single(e_d[:, None].expand(-1, self.args.negatives, -1),
                                        drugs[self.tensor(neg_i)])
            else:
                _, i, j = self.tensor(batch).T
                a, b = self.tensor(self._pretrain_negative_pairs(len(batch))).unbind(-1)
                pos = self.model.pair_bias(self.model.pair(drugs[i], drugs[j])).squeeze(-1)
                neg = self.model.pair_bias(self.model.pair(drugs[a], drugs[b])).squeeze(-1)
            return F.softplus(neg - pos[:, None]).mean()

        # Every `encoder_every`-th batch re-encodes the graph with gradients and updates the
        # KG encoder jointly with the head; the batches in between reuse those (detached)
        # embeddings and only update the head. The default of 1 trains end to end.
        scorer = torch.optim.AdamW(head.parameters(), lr=self.args.lr)
        joint = torch.optim.AdamW(self.model.parameters(), lr=self.args.lr)
        every = self.args.encoder_every
        # Phase 1 target-edge masking: each epoch splits the supervised KG edges into
        # folds of `mask_fraction`; a fold is trained on a graph without its own edges.
        mask = phase == 1 and self.args.mask_fraction > 0
        folds = max(1, round(1 / self.args.mask_fraction)) if mask else 1
        step = 0
        for epoch in range(1, epochs + 1):
            self.model.train()
            order = self.rng.permutation(len(rows))
            total = torch.zeros((), device=self.device)
            batches = encoder_steps = 0
            for fold in np.array_split(order, folds):
                if not len(fold):
                    continue
                edges, set_inputs = self._fold_inputs(rows[fold]) if mask else (self.edges, None)
                fresh = False
                for start, stop in chunks(len(fold), self.args.batch_size):
                    batch = rows[fold[start:stop]]
                    # The first batch of a fold always re-encodes on the fold's graph.
                    if step % every == 0 or not fresh:
                        fresh = True
                        joint.zero_grad(set_to_none=True)
                        drugs, diseases = self.model.encode(edges, set_inputs=set_inputs)
                        loss = loss_for(batch, drugs, diseases)
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                        joint.step()
                        drugs, diseases = drugs.detach(), diseases.detach()
                        encoder_steps += 1
                    else:
                        scorer.zero_grad(set_to_none=True)
                        loss = loss_for(batch, drugs, diseases)
                        loss.backward()
                        scorer.step()
                    total += loss.detach()
                    batches += 1
                    step += 1
            LOG.info("phase=%s epoch=%s loss=%.5f batches=%s encoder_steps=%s",
                     phase, epoch, total.item() / batches, batches, encoder_steps)

    @torch.no_grad()
    def prepare(self):
        self.drugs, self.diseases = self._encode()
        self.pairs = torch.empty((self.data.n_pairs, self.model.pair_bias.in_features),
                                 dtype=self.drugs.dtype, device=self.device)
        for start, stop in chunks(self.data.n_pairs, self.args.pair_chunk):
            self.pairs[start:stop] = self.model.pair(
                self.drugs[self.i[start:stop]], self.drugs[self.j[start:stop]])
        self.pair_inverse_norm = None
        if self.model.soft_neighbors:
            self.pair_inverse_norm = self.pairs.norm(dim=1).clamp_min(1e-12).reciprocal()
            labels = self.data.splits["train"]
            d, i, j = labels.T
            pos = self.tensor(pair_id(i, j, self.data.n_drugs))
            disease_ids = self.tensor(d)
            prototypes = self.pairs.new_zeros((len(self.diseases), self.pairs.shape[1]))
            prototypes.index_add_(0, disease_ids, self.pairs[pos] * self.pair_inverse_norm[pos, None])
            counts = torch.bincount(disease_ids, minlength=len(self.diseases)).clamp_min(1)
            self.training_prototypes = prototypes / counts[:, None]
            self.neighbor_prototypes = {}

    @torch.no_grad()
    def prototypes_for(self, d_ids):
        if not self.model.soft_neighbors:
            return None
        for d in d_ids:
            if d not in self.neighbor_prototypes:
                self.neighbor_prototypes[d] = self.evidence.neighbor_prototypes(
                    d, self.training_prototypes)
        return torch.stack([self.neighbor_prototypes[d] for d in d_ids])

    @torch.no_grad()
    def single_table(self, disease_emb):
        n, batch = len(self.drugs), len(disease_emb)
        return self.model.single(disease_emb[:, None].expand(-1, n, -1),
                                 self.drugs[None].expand(batch, -1, -1))

    def fine_block(self, context, evidence, pair_base, singles, start, stop):
        """Final score of one pair block: weighted coarse S2 sum plus fine ranking.

        Training and inference share this function, so the full-space loss optimizes
        exactly the score that is ranked."""
        z = self.pairs[start:stop]
        i, j = self.i[start:stop], self.j[start:stop]
        inv = None if self.pair_inverse_norm is None else self.pair_inverse_norm[start:stop]
        interaction = self.model.interaction_block(context, z, i, j, inv) + pair_base[start:stop]
        return self.model.combine(singles[:, i] + singles[:, j], interaction,
                                  evidence.block(start, stop, i, j), evidence.context)

    def _positive_columns(self, d_ids, start, stop):
        rows, cols, targets, front = [], [], [], []
        for row, d in enumerate(d_ids):
            pos = self.data.by_disease["train"][d]
            lo, hi = pos.searchsorted([start, stop])
            if hi != lo:
                cols.append(pos[lo:hi] - start)
                rows.extend([row] * (hi - lo))
                targets.extend(self.positive_targets[d][lo:hi])
                front.extend([1 / len(pos)] * (hi - lo))
        if not cols:
            return None
        return (self.tensor(np.asarray(rows, dtype=np.int64)), self.tensor(np.concatenate(cols)),
                self.tensor(np.asarray(targets, dtype=np.float32)),
                self.tensor(np.asarray(front, dtype=np.float32)))

    def full_space_backward(self, d_ids):
        """Differentiate the full-space fine-ranking loss in two passes.

        Loss per disease = softmax NLL over all pairs
            + front_weight * mean_p softplus(log sum_{c not positive} exp((s_c - s_p) / T)
                                             - log target_rank),
        the head-rank penalty: a positive is penalized once its soft rank among the
        non-positive pairs exceeds target_rank. Pass 1 collects log Z, the competitor
        log-mass M and the positive scores; pass 2 forms the exact gradient per block:
            dL/ds_c = softmax(s)_c - target_c + w/T * exp(s_c / T - M) * sum_p a_p   (c not positive)
            dL/ds_p = ... - w/T * a_p,   a_p = sigmoid(M - s_p / T - log target) / n_pos."""
        disease_emb = self.diseases[self.tensor(d_ids)]
        context = self.model.fine_context(disease_emb, self.drugs, self.prototypes_for(d_ids))
        # Accumulate each block's gradients on the small tables, then backpropagate
        # through the projections once without retaining the block graphs.
        block_context = tuple(table.detach().requires_grad_() for table in context)
        pair_base = self.model.pair_bias(self.pairs).squeeze(-1)
        cached_base = pair_base.detach()
        base_grad = torch.empty_like(cached_base)
        evidence = self.evidence.batch(d_ids, self.device, self.args.pair_dropout,
                                       int(self.rng.integers(2 ** 31)))
        singles = self.single_table(disease_emb)
        block_size = self.args.pair_chunk
        count = len(d_ids)
        weight = self.args.front_weight
        temperature = self.args.front_temperature
        log_target = float(np.log(self.args.front_target_rank))
        log_z = torch.full((count,), -torch.inf, device=self.device)
        competitors = torch.full((count,), -torch.inf, device=self.device)
        positive_mean = torch.zeros((), device=self.device)
        positive_scores = {}
        with torch.no_grad():
            for start, stop in chunks(self.data.n_pairs, block_size):
                scores = self.fine_block(block_context, evidence, cached_base, singles,
                                         start, stop)
                log_z = torch.logaddexp(log_z, scores.logsumexp(dim=1))
                positive = self._positive_columns(d_ids, start, stop)
                if positive is not None:
                    row, col, target, _ = positive
                    positive_mean += (scores[row, col] * target).sum()
                    positive_scores[start] = scores[row, col]
                if weight:
                    tempered = scores / temperature
                    if positive is not None:
                        tempered[row, col] = -torch.inf
                    competitors = torch.logaddexp(competitors, tempered.logsumexp(dim=1))
            front_loss = torch.zeros((), device=self.device)
            pull = {}
            mass = torch.zeros((count,), device=self.device)
            if weight:
                for start, s_p in positive_scores.items():
                    row, _, _, share = self._positive_columns(d_ids, start,
                                                              min(start + block_size,
                                                                  self.data.n_pairs))
                    excess = competitors[row] - s_p / temperature - log_target
                    front_loss += (F.softplus(excess) * share).sum()
                    pull[start] = excess.sigmoid() * share
                    mass.index_add_(0, row, pull[start])

        for start, stop in chunks(self.data.n_pairs, block_size):
            scores = self.fine_block(block_context, evidence, cached_base, singles,
                                     start, stop)
            with torch.no_grad():
                grad = (scores - log_z[:, None]).exp()
                positive = self._positive_columns(d_ids, start, stop)
                if weight:
                    push = (scores / temperature - competitors[:, None]).exp()
                    push.mul_(mass[:, None] * (weight / temperature))
                    if positive is not None:
                        push[positive[0], positive[1]] = 0
                    grad += push
                if positive is not None:
                    row, col, target, _ = positive
                    grad[row, col] -= target
                    if weight:
                        grad[row, col] -= pull[start] * (weight / temperature)
                grad.div_(count)
                base_grad[start:stop] = grad.sum(0)
            scores.backward(grad)
        torch.autograd.backward((*context, pair_base),
                                (*(table.grad for table in block_context), base_grad))
        nll = (log_z.sum() - positive_mean) / count
        self.last_terms = (nll.item(), (front_loss / count).item())
        return nll + weight * front_loss / count

    def full_epochs(self):
        if not self.args.full_epochs:
            return
        self.model.freeze_for_full_space()
        LOG.info("KG encoder, drug-pair encoder and S2 frozen for full-space fine ranking")
        self.prepare()
        scalars = self.model.scalar_parameters()
        scalar_ids = {id(p) for p in scalars}
        others = [p for p in self.model.parameters()
                  if p.requires_grad and id(p) not in scalar_ids]
        opt = torch.optim.AdamW([
            {"params": others},
            {"params": scalars, "lr": self.args.evidence_lr, "weight_decay": 0.0},
        ], lr=self.args.full_lr)
        if self.task == "drug":
            queries = np.asarray(sorted(self.data.by_pair["train"]), dtype=np.int64)
            LOG.info("drug task: ranking %s candidate diseases for each of %s training "
                     "drug pairs", len(self.candidates), len(queries))
        else:
            queries = np.asarray(sorted(self.data.by_disease["train"]), dtype=np.int64)
        steps = self.args.full_epochs * -(-len(queries) // self.args.disease_batch)
        if self.args.full_schedule == "cosine":
            # Cosine decay to 10% of each group's learning rate over all full-space steps.
            schedule = torch.optim.lr_scheduler.LambdaLR(
                opt, lambda step: 0.1 + 0.45 * (1 + np.cos(np.pi * min(step, steps) / steps)))
        else:
            schedule = None
        backward = (self.drug_space_backward if self.task == "drug"
                    else self.full_space_backward)
        for epoch in range(1, self.args.full_epochs + 1):
            order = self.rng.permutation(queries)
            total = torch.zeros((), device=self.device)
            nll_total = front_total = 0.0
            for start, stop in chunks(len(order), self.args.disease_batch):
                opt.zero_grad(set_to_none=True)
                loss = backward(order[start:stop])
                if self.args.scalar_l2:
                    # The availability weight otherwise grows without bound under softmax.
                    (self.args.scalar_l2 * self.model.evidence_weight.square().sum()).backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                opt.step()
                if schedule is not None:
                    schedule.step()
                total += loss * (stop - start)
                nll_total += self.last_terms[0] * (stop - start)
                front_total += self.last_terms[1] * (stop - start)
            LOG.info("full-space epoch=%s loss=%.5f nll=%.5f front=%.5f coarse_weight=%.4f "
                     "evidence_weight=%s", epoch, total.item() / len(queries),
                     nll_total / len(queries), front_total / len(queries),
                     self.model.coarse_weight.item(),
                     [round(w, 4) for w in self.model.evidence_weight.tolist()])
            yield epoch

    @torch.no_grad()
    def all_scores(self, d_ids, pair_base=None):
        disease_emb = self.diseases[self.tensor(d_ids)]
        evidence = self.evidence.batch(d_ids, self.device)
        singles = self.single_table(disease_emb)
        context = self.model.fine_context(disease_emb, self.drugs, self.prototypes_for(d_ids))
        if pair_base is None:
            pair_base = self.model.pair_bias(self.pairs).squeeze(-1)
        scores = torch.empty((len(d_ids), self.data.n_pairs), device=self.device)
        for start, stop in chunks(self.data.n_pairs, self.args.pair_chunk):
            scores[:, start:stop] = self.fine_block(context, evidence, pair_base, singles,
                                                    start, stop)
        return scores

    def pair_scores(self, p_ids, pair_base=None, grad=False):
        """Score a batch of drug pairs against every candidate disease.

        Returns (batch pairs, candidate diseases). The per-disease tables and the
        evidence rows are built once per disease chunk and shared by the batch's pairs;
        each pair then reuses `fine_block` with a one-pair wide block, so the drug task
        scores exactly the same function as the disease task."""
        if pair_base is None:
            pair_base = self.model.pair_bias(self.pairs).squeeze(-1)
        columns = []
        for lo, hi in chunks(len(self.candidates), self.args.disease_chunk):
            ids = [int(d) for d in self.candidates[lo:hi]]
            disease_emb = self.diseases[self.tensor(np.asarray(ids))]
            evidence = self.evidence.batch(ids, self.device)
            singles = self.single_table(disease_emb)
            context = self.model.fine_context(disease_emb, self.drugs,
                                              self.prototypes_for(ids))
            block = [self.fine_block(context, evidence, pair_base, singles, int(p),
                                     int(p) + 1).squeeze(1) for p in p_ids]
            columns.append(torch.stack(block))
        scores = torch.cat(columns, dim=1)
        return scores if grad else scores.detach()

    def drug_space_backward(self, p_ids):
        """Loss and gradients for one batch of drug pairs over all candidate diseases.

        The candidate axis is small enough to hold in one graph, so this needs no
        blockwise two-pass trick: the objective is the same softmax NLL plus head-rank
        penalty as the disease task, with diseases in place of pairs."""
        scores = self.pair_scores(p_ids, grad=True)
        weight = self.args.front_weight
        temperature = self.args.front_temperature
        log_target = float(np.log(self.args.front_target_rank))
        log_z = scores.logsumexp(dim=1)
        nll = log_z.clone()
        front = torch.zeros((), device=self.device)
        for row, p in enumerate(p_ids):
            positives = self.data.by_pair["train"][int(p)]
            slots = self.tensor(self.candidate_slot[positives])
            target = self.tensor(self.pair_targets[int(p)])
            nll[row] = log_z[row] - (scores[row, slots] * target).sum()
            if weight:
                tempered = (scores[row] / temperature).index_fill(0, slots, -torch.inf)
                excess = tempered.logsumexp(0) - scores[row, slots] / temperature - log_target
                front = front + F.softplus(excess).mean()
        count = len(p_ids)
        nll = nll.mean()
        front = front / count
        self.last_terms = (nll.item(), front.item())
        return nll + weight * front

    def _filtered(self, d, positives):
        """Training ground truth removed from disease d's candidates; its own
        evaluation positives always stay. `disease` removes d's training pairs (the usual
        filtered setting, as in KG_bib_2); `all` removes every training pair."""
        known = (self.pair_known if self.args.filter_train == "all"
                 else self.train_known.get(d, set()))
        return known.difference(positives.tolist())

    def _filtered_diseases(self, p, positives):
        """Mirror of `_filtered` for the drug task: training diseases of pair p removed
        from the candidate diseases, with p's own evaluation positives kept."""
        known = (self.disease_known if self.args.filter_train == "all"
                 else self.pair_train_known.get(p, set()))
        return known.difference(positives.tolist())

    @staticmethod
    def disease_metrics(ranks, candidates):
        """Per-disease ranking metrics from the 1-based ranks of its positives.

        AUROC counts, for each positive, the negatives scored above it; AUPR is average
        precision over the positives."""
        ranks = np.sort(np.asarray(ranks, dtype=np.float64))
        k = np.arange(1, len(ranks) + 1)
        negatives = candidates - len(ranks)
        negatives_above = ranks - k
        return {"MRR": float((1 / ranks).mean()),
                "Hits@1": float((ranks <= 1).mean()),
                "Hits@10": float((ranks <= 10).mean()),
                "Hits@100": float((ranks <= 100).mean()),
                "AUROC": float(1 - negatives_above.mean() / negatives) if negatives else 1.0,
                "AUPR": float((k / ranks).mean())}

    @torch.no_grad()
    def evaluate(self, split, ranks_path=None):
        """Query-macro metrics: MRR, Hits@1/10/100, AUROC and AUPR are computed inside
        one query and then averaged over queries, so the disease task reports a
        disease-centred mean (one weight per disease) and the drug task reports a
        drug-pair-centred mean (one weight per pair). `record_*` keys are the
        record-level means, kept only as a diagnostic.

        The query is a disease (disease task, ranking drug pairs) or a drug pair (drug
        task, ranking diseases). The disease task uses standard filtered ranks (other
        positives removed) and ranks unseen pairs against the full space minus every
        training pair; see `_evaluate_disease`. The drug task keeps the original
        `disease_metrics`. Groups average over the queries that have records in them."""
        if split == "train" or split not in self.data.by_disease:
            raise ValueError(f"Unknown evaluation split: {split}")
        self.model.eval()
        if self.task == "drug":
            return self._evaluate_drug(split, ranks_path)
        return self._evaluate_disease(split, ranks_path)

    def _negatives_above(self, scores, removed, pos_ids):
        """Count, for each positive, the remaining candidates ranked above it.

        `removed` marks pairs taken out of the candidate set (they are set to -inf, so
        they never count). Ties with a remaining candidate are broken by pair id, as in
        the original evaluation, so the order is strict and deterministic."""
        masked = scores.masked_fill(removed, -torch.inf)
        thresholds = scores[pos_ids]
        counts = torch.zeros(len(pos_ids), dtype=torch.long, device=self.device)
        for a, b in chunks(self.data.n_pairs, self.args.pair_chunk):
            block = masked[a:b]
            block_ids = torch.arange(a, b, device=self.device)
            for lo, hi in chunks(len(pos_ids), 32):
                threshold = thresholds[lo:hi, None]
                ids = pos_ids[lo:hi, None]
                counts[lo:hi] += ((block > threshold) |
                                  ((block == threshold) & (block_ids < ids))).sum(1)
        return counts.cpu().numpy()

    @staticmethod
    def filtered_metrics(negatives_above, negatives):
        """Per-disease metrics in the standard filtered setting.

        negatives_above[k] is the number of negatives ranked above positive k, so the
        filtered rank is negatives_above + 1. AUROC = 1 - mean(negatives above) /
        #negatives; AUPRC is average precision over the positives in the list made of
        these positives and the negatives."""
        above = np.sort(np.asarray(negatives_above, dtype=np.float64))
        ranks = above + 1
        k = np.arange(1, len(above) + 1)
        return {"MRR": float((1 / ranks).mean()),
                "Hits@1": float((ranks <= 1).mean()),
                "Hits@10": float((ranks <= 10).mean()),
                "Hits@100": float((ranks <= 100).mean()),
                "AUROC": float(1 - above.mean() / negatives) if negatives else 1.0,
                "AUPRC": float((k / (above + k)).mean())}

    @torch.no_grad()
    def _evaluate_disease(self, split, ranks_path=None):
        """Disease-centred, standard filtered evaluation of the disease task.

        For disease d with evaluation positives P_d (all groups):
          * all / seen_pair: candidates = every pair minus the training pairs selected by
            --filter-train (d's own, or every training pair) minus P_d; each positive is
            ranked against these negatives only.
          * unseen_pair: candidates = every pair minus EVERY training pair (seen in any
            training disease) minus P_d, whatever --filter-train says; each unseen
            positive of d is ranked against these negatives only.
        MRR, Hits@1/10/100, AUROC and AUPRC are computed inside each disease and then
        averaged over the diseases that have records in the group."""
        n_pairs = self.data.n_pairs
        if getattr(self, "_seen_mask", None) is None or self._seen_mask.device != self.device:
            self._seen_mask = torch.zeros(n_pairs, dtype=torch.bool, device=self.device)
            self._seen_mask[self.tensor(self.data.train_pairs)] = True
        per_disease = defaultdict(list)
        records = []
        cases = self.data.by_disease[split]
        diseases = sorted(cases)
        pair_base = self.model.pair_bias(self.pairs).squeeze(-1)
        for start, stop in chunks(len(diseases), self.args.disease_batch):
            batch = diseases[start:stop]
            all_scores = self.all_scores(batch, pair_base)
            for d, scores in zip(batch, all_scores):
                positives = np.asarray(cases[d], dtype=np.int64)
                pos_ids = self.tensor(positives)
                seen = self._seen_mask[pos_ids].cpu().numpy()

                # Setting of `all` and `seen_pair`: --filter-train, minus every positive.
                removed = (self._seen_mask.clone() if self.args.filter_train == "all"
                           else torch.zeros(n_pairs, dtype=torch.bool, device=self.device))
                own = self.train_known.get(d)
                if own and self.args.filter_train != "all":
                    removed[self.tensor(np.fromiter(own, dtype=np.int64))] = True
                removed[pos_ids] = True
                general_above = self._negatives_above(scores, removed, pos_ids)
                general_negatives = n_pairs - int(removed.sum())
                per_disease["all"].append(
                    self.filtered_metrics(general_above, general_negatives))
                if seen.any():
                    per_disease["seen_pair"].append(
                        self.filtered_metrics(general_above[seen], general_negatives))

                # Setting of `unseen_pair`: every training pair and every positive removed.
                unseen_above = np.full(len(positives), -1, dtype=np.int64)
                if (~seen).any():
                    strict = self._seen_mask.clone()
                    strict[pos_ids] = True
                    unseen_ids = pos_ids[self.tensor(~seen)]
                    unseen_above[~seen] = self._negatives_above(scores, strict, unseen_ids)
                    strict_negatives = n_pairs - int(strict.sum())
                    per_disease["unseen_pair"].append(
                        self.filtered_metrics(unseen_above[~seen], strict_negatives))

                for k, pair in enumerate(positives.tolist()):
                    group = "seen_pair" if seen[k] else "unseen_pair"
                    group_rank = int(general_above[k] if seen[k] else unseen_above[k]) + 1
                    records.append((d, pair, group_rank, group, int(general_above[k]) + 1))
        result = {}
        for group, rows in per_disease.items():
            ranks = np.asarray([r[2] if group != "all" else r[4] for r in records
                                if group == "all" or r[3] == group], dtype=np.float64)
            result[group] = {"diseases": len(rows), "n": len(ranks),
                             **{key: float(np.mean([row[key] for row in rows]))
                                for key in rows[0]},
                             "record_MRR": float((1 / ranks).mean()),
                             "record_Hits@100": float((ranks <= 100).mean())}
        result["all"]["average"] = "disease"
        result["all"]["candidates"] = f"filtered ({self.args.filter_train})"
        if "unseen_pair" in result:
            result["unseen_pair"]["candidates"] = "full space minus all training pairs"
        if ranks_path is not None:
            self.write_disease_ranks(ranks_path, records)
        return result

    @torch.no_grad()
    def list_ranks(self, split):
        """One row per evaluation record (disease, drug pair) of the disease task, with
        its score and its rank under three candidate sets of that disease's full space:

          rank_raw:        every pair minus the --filter-train training pairs; the
                           disease's other positives still compete (original logs).
          rank_filtered:   as rank_raw, with every positive of the disease removed
                           (standard filtered rank; `all` / `seen_pair` metrics).
          rank_no_seen:    every pair minus EVERY training pair minus every positive
                           of the disease (`unseen_pair` metrics).
        rank_group is the rank the group metrics use: rank_no_seen for an unseen pair,
        rank_filtered for a seen one. Each rank is 1 + candidates ranked above, ties
        broken by pair id."""
        if self.task != "disease":
            raise ValueError("list_ranks supports the disease task only")
        if split == "train" or split not in self.data.by_disease:
            raise ValueError(f"Unknown evaluation split: {split}")
        self.model.eval()
        n_pairs = self.data.n_pairs
        seen_mask = torch.zeros(n_pairs, dtype=torch.bool, device=self.device)
        seen_mask[self.tensor(self.data.train_pairs)] = True
        cases = self.data.by_disease[split]
        diseases = sorted(cases)
        pair_base = self.model.pair_bias(self.pairs).squeeze(-1)
        rows = []
        for start, stop in chunks(len(diseases), self.args.disease_batch):
            batch = diseases[start:stop]
            for d, scores in zip(batch, self.all_scores(batch, pair_base)):
                positives = np.asarray(cases[d], dtype=np.int64)
                pos_ids = self.tensor(positives)
                seen = seen_mask[pos_ids].cpu().numpy()
                known = (seen_mask.clone() if self.args.filter_train == "all"
                         else torch.zeros(n_pairs, dtype=torch.bool, device=self.device))
                own = self.train_known.get(d)
                if own and self.args.filter_train != "all":
                    known[self.tensor(np.fromiter(own, dtype=np.int64))] = True
                known[pos_ids] = False          # the disease's own positives stay ranked
                raw = self._negatives_above(scores, known, pos_ids) + 1
                filtered_removed = known.clone()
                filtered_removed[pos_ids] = True
                filtered = self._negatives_above(scores, filtered_removed, pos_ids) + 1
                strict = seen_mask.clone()
                strict[pos_ids] = True
                no_seen = self._negatives_above(scores, strict, pos_ids) + 1
                n_raw = n_pairs - int(known.sum())
                n_filtered = n_pairs - int(filtered_removed.sum())
                n_strict = n_pairs - int(strict.sum())
                pos_scores = scores[pos_ids].float().cpu().numpy()
                for k, pair in enumerate(positives.tolist()):
                    rows.append({
                        "disease": d, "pair": pair,
                        "group": "seen_pair" if seen[k] else "unseen_pair",
                        "score": float(pos_scores[k]),
                        "rank_raw": int(raw[k]), "rank_filtered": int(filtered[k]),
                        "rank_no_seen": int(no_seen[k]),
                        "rank_group": int(filtered[k] if seen[k] else no_seen[k]),
                        "positives": len(positives),
                        "candidates_raw": n_raw,
                        "negatives_filtered": n_filtered, "negatives_no_seen": n_strict})
        return rows

    def write_disease_ranks(self, path, records):
        """rank: filtered rank in the record's group setting (unseen pairs ranked
        without any training pair); rank_all: filtered rank in the `all` setting."""
        drugs, diseases = self.data.ids["drug"], self.data.ids["disease"]
        i, j = np.triu_indices(self.data.n_drugs, k=1)
        with open(path, "w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(("disease_id", "drug1_id", "drug2_id", "rank", "group", "rank_all"))
            for d, pair, rank, group, rank_all in records:
                writer.writerow((diseases[d], drugs[i[pair]], drugs[j[pair]], rank, group,
                                 rank_all))

    @torch.no_grad()
    def _evaluate_drug(self, split, ranks_path=None):
        """Rank every candidate disease for each labelled drug pair of the split."""
        per_pair = defaultdict(list)
        records = []
        cases = self.data.by_pair[split]
        pairs = sorted(cases)
        pair_base = self.model.pair_bias(self.pairs).squeeze(-1)
        for start, stop in chunks(len(pairs), self.args.disease_batch):
            batch = pairs[start:stop]
            scores = self.pair_scores(batch, pair_base)
            for p, row in zip(batch, scores):
                positives = cases[p]
                known = self._filtered_diseases(p, positives)
                if known:
                    hidden = self.candidate_slot[np.fromiter(known, dtype=np.int64)]
                    hidden = hidden[hidden >= 0]
                    if len(hidden):
                        row[self.tensor(hidden)] = -torch.inf
                slots = self.candidate_slot[positives]
                scored = slots >= 0
                if not scored.any():
                    continue
                pos_ids = self.tensor(slots[scored])
                thresholds = row[pos_ids]
                ranks = (1 + ((row[None, :] > thresholds[:, None]) |
                              ((row[None, :] == thresholds[:, None]) &
                               (torch.arange(len(row), device=self.device)[None, :]
                                < pos_ids[:, None]))).sum(1)).cpu().tolist()
                # Candidates left after the filtered diseases were masked out.
                candidates = int(torch.isfinite(row).sum())
                per_pair["all"].append(self.disease_metrics(ranks, candidates))
                grouped = defaultdict(list)
                for d, rank in zip(positives[scored].tolist(), ranks):
                    group = ("seen_disease" if d in self.disease_known
                             else "unseen_disease")
                    grouped[group].append(rank)
                    records.append((d, int(p), rank, group))
                for group, group_ranks in grouped.items():
                    metrics = self.disease_metrics(group_ranks, candidates)
                    per_pair[group].append({key: metrics[key] for key in
                                            ("MRR", "Hits@1", "Hits@10", "Hits@100")})
        result = {}
        for group, rows in per_pair.items():
            n = sum(1 for record in records if group == "all" or record[3] == group)
            result[group] = {"pairs": len(rows), "n": n,
                             **{key: float(np.mean([row[key] for row in rows]))
                                for key in rows[0]}}
        all_ranks = np.asarray([record[2] for record in records], dtype=np.float64)
        result["all"]["average"] = "drug_pair"
        result["all"]["record_MRR"] = float((1 / all_ranks).mean())
        result["all"]["record_Hits@100"] = float((all_ranks <= 100).mean())
        if ranks_path is not None:
            self.write_ranks(ranks_path, records)
        return result

    def write_ranks(self, path, records):
        drugs, diseases = self.data.ids["drug"], self.data.ids["disease"]
        n = self.data.n_drugs
        i, j = np.triu_indices(n, k=1)
        with open(path, "w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(("disease_id", "drug1_id", "drug2_id", "rank", "group"))
            for d, pair, rank, group in records:
                writer.writerow((diseases[d], drugs[i[pair]], drugs[j[pair]], rank, group))

    @torch.no_grad()
    def rank_diseases(self, p, top):
        """Top diseases for one drug pair, the drug task's counterpart of `rank`."""
        row = self.pair_scores([p])[0]
        known = self.pair_train_known.get(p, set())
        if known:
            hidden = self.candidate_slot[np.fromiter(known, dtype=np.int64)]
            hidden = hidden[hidden >= 0]
            if len(hidden):
                row[self.tensor(hidden)] = -torch.inf
        top = min(top, int(torch.isfinite(row).sum()))
        if top == 0:
            return []
        chosen = row.topk(top).indices
        ids = self.data.ids["disease"]
        return [{"disease": ids[int(self.candidates[c])], "score": float(row[c])}
                for c in chosen.tolist()]

    @torch.no_grad()
    def full_ranking(self, d, exclude="disease"):
        """Every drug pair of disease d's full space, best first.

        exclude: "none" keeps every pair; "disease" drops d's own training pairs (as in
        `rank`); "all" drops every training pair (seen in any training disease).
        Returns (pair ids, scores) as CPU numpy arrays in rank order; ties are ordered
        by pair id, as in evaluation."""
        if self.task != "disease":
            raise ValueError("full_ranking supports the disease task only")
        self.model.eval()
        scores = self.all_scores([d])[0]
        keep = torch.ones(self.data.n_pairs, dtype=torch.bool, device=self.device)
        if exclude == "all":
            keep[self.tensor(np.asarray(self.data.train_pairs, dtype=np.int64))] = False
        elif exclude == "disease":
            own = self.train_known.get(d)
            if own:
                keep[self.tensor(np.fromiter(own, dtype=np.int64))] = False
        elif exclude != "none":
            raise ValueError(f"Unknown exclude option: {exclude}")
        ids = keep.nonzero().flatten()
        order = torch.sort(scores[ids], descending=True, stable=True).indices
        ids = ids[order]
        return ids.cpu().numpy(), scores[ids].float().cpu().numpy()

    @torch.no_grad()
    def rank(self, d, top):
        scores = self.all_scores([d])[0]
        known = self.train_known.get(d, set())
        if known:
            scores[self.tensor(np.fromiter(known, dtype=np.int64))] = -torch.inf
        top = min(top, self.data.n_pairs - len(known))
        if top == 0:
            return []
        threshold = scores.topk(top).values[-1]
        above = (scores > threshold).nonzero().flatten()
        tied = (scores == threshold).nonzero().flatten()[:top - len(above)]
        chosen = torch.cat((above, tied))
        chosen = chosen[scores[chosen].argsort(descending=True, stable=True)]
        ids = self.data.ids["drug"]
        return [{"drug1": ids[i], "drug2": ids[j], "score": score}
                for i, j, score in zip(self.i[chosen].tolist(), self.j[chosen].tolist(),
                                       scores[chosen].tolist())]
