"""Relation-aware full-graph encoder and symmetric, factorized pair scorer."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from evidence import CONTEXT_FEATURES, feature_count


class GraphLayer(nn.Module):
    def __init__(self, width, n_relations, dropout, edge_chunk, composition):
        super().__init__()
        self.relations = nn.Parameter(torch.empty(n_relations, width))
        nn.init.normal_(self.relations, std=width ** -0.5)
        self.direction = nn.ModuleList(nn.Linear(width, width, bias=False) for _ in range(2))
        self.self_loop = nn.Linear(width, width)
        self.norm = nn.LayerNorm(width)
        self.value = nn.Linear(width, width, bias=False)
        self.relation_key = nn.Linear(width, width, bias=False)
        self.gate = nn.Linear(2 * width, 1)
        self.attention_norm = nn.LayerNorm(width)
        self.dropout = nn.Dropout(dropout)
        self.chunk = edge_chunk
        self.composition = composition

    def forward(self, x, edges):
        corr = bool(edges) and self.composition == "corr"
        node_fft = torch.fft.rfft(x) if corr else None
        relation_fft = torch.fft.rfft(self.relations) if corr else None
        aggregate = [torch.zeros_like(x), torch.zeros_like(x)]
        for rel, direction, index in edges:
            for part in index.split(self.chunk, dim=1):
                src, dst = part
                if corr:
                    message = torch.fft.irfft(
                        node_fft[src].conj() * relation_fft[rel], n=x.shape[-1])
                else:
                    message = x[src] * self.relations[rel]
                aggregate[direction].index_add_(0, dst, self.dropout(message))
        x = F.gelu(self.norm(self.self_loop(x) + self.direction[0](aggregate[0])
                             + self.direction[1](aggregate[1])))
        value = self.value(x)
        keys = self.relation_key(self.relations)
        context = torch.zeros_like(x)
        for rel, _, index in edges:
            for part in index.split(self.chunk, dim=1):
                src, dst = part
                features = torch.cat((x[dst], x[src] * keys[rel]), dim=-1)
                weight = self.gate(F.leaky_relu(features, 0.2)).sigmoid()
                context.index_add_(0, dst, self.dropout(value[src] * weight))
        return self.dropout(self.attention_norm(x + context))


class SetEncoder(nn.Module):
    """Transformer over an entity's typed KG-neighbor set.

    A drug or disease is a SET of annotations (its target genes, phenotypes, comorbid
    diseases, known indications), so there is no position encoding: order carries no
    meaning. The CLS token is seeded with the entity's own embedding and read out as the
    entity's representation, which lets a disease that was never seen in training still be
    described by its annotations. `id_dropout` replaces that seed with a learned MASK
    vector during training, so the encoder cannot lean on the entity id alone."""

    def __init__(self, width, n_slots, layers=2, heads=4, dropout=0.1, id_dropout=0.15):
        super().__init__()
        self.slot = nn.Embedding(n_slots + 1, width)          # slot 0 is reserved for CLS
        nn.init.normal_(self.slot.weight, std=width ** -0.5)
        self.mask_token = nn.Parameter(torch.zeros(width))
        self.id_dropout = id_dropout
        self.input_norm = nn.LayerNorm(width)
        self.blocks = nn.ModuleList(
            nn.TransformerEncoderLayer(width, heads, dim_feedforward=4 * width,
                                       dropout=dropout, activation="gelu",
                                       batch_first=True, norm_first=True)
            for _ in range(layers))
        self.out = nn.Linear(width, width, bias=False)
        # Zero init: the set encoder starts as a no-op, so training begins from exactly
        # the message-passing behaviour and the ablation is clean.
        nn.init.zeros_(self.out.weight)

    def forward(self, seed, tokens, slots, mask):
        """seed: (B, width) the entities' own embeddings; tokens/slots/mask: (B, K)."""
        if self.training and self.id_dropout:
            drop = torch.rand(len(seed), 1, device=seed.device) < self.id_dropout
            seed = torch.where(drop, self.mask_token.expand_as(seed), seed)
        x = torch.cat((seed[:, None] + self.slot.weight[0],
                       tokens + self.slot(slots + 1)), dim=1)
        x = self.input_norm(x)
        # CLS is always visible; padded neighbor positions are not.
        pad = torch.cat((torch.zeros_like(mask[:, :1]), ~mask), dim=1)
        for block in self.blocks:
            x = block(x, src_key_padding_mask=pad)
        return self.out(x[:, 0])


class Ranker(nn.Module):
    def __init__(self, dataset, width=64, pair_dim=64, layers=2,
                 dropout=0.1, edge_chunk=32768, composition="corr",
                 interaction="cross-attention", attention_dim=32,
                 pair_residual_dim=16, soft_neighbors=True, extra_evidence=True,
                 drug_evidence=True, network_evidence=True, fusion="mlp", fusion_hidden=32,
                 compat_evidence=True, evidence_version=2, set_encoder=True,
                 set_layers=2, set_heads=4, set_tokens=24, id_dropout=0.15,
                 set_chunk=4096, network_zscore=True, network_permutations=50):
        super().__init__()
        # Recorded in the checkpoint's model_config for reproducibility; the evidence
        # module reads them. They do not change any tensor shape here.
        self.network_zscore = network_zscore
        self.network_permutations = network_permutations
        self.drug_count = dataset.n_drugs
        self.disease_count = len(dataset.ids["disease"])
        self.embeddings = nn.ModuleList(nn.Embedding(len(dataset.ids[kind]), width)
                                        for kind in dataset.types)
        for table in self.embeddings:
            nn.init.normal_(table.weight, std=width ** -0.5)
        self.graph = nn.ModuleList(GraphLayer(width, dataset.n_relations, dropout,
                                              edge_chunk, composition)
                                   for _ in range(layers))
        self.set_chunk = set_chunk
        self.set_encoder = None
        if set_encoder:
            tokens, slots, mask = dataset.set_inputs(set_tokens)
            self.register_buffer("set_token_ids", torch.as_tensor(tokens), persistent=False)
            self.register_buffer("set_slot_ids", torch.as_tensor(slots), persistent=False)
            self.register_buffer("set_mask", torch.as_tensor(mask), persistent=False)
            self.set_encoder = SetEncoder(width, dataset.n_relations, set_layers, set_heads,
                                          dropout, id_dropout)
        self.s2 = nn.Sequential(nn.Linear(width * 3, width), nn.GELU(),
                                nn.Linear(width, 1))
        self.pair_encoder = nn.Sequential(nn.Linear(width * 3, width), nn.GELU(),
                                          nn.Linear(width, pair_dim), nn.LayerNorm(pair_dim))
        self.pair_bias = nn.Linear(pair_dim, 1, bias=False)
        self.interaction = interaction
        if interaction == "cross-attention":
            self.query = nn.Linear(width, attention_dim, bias=False)
            self.key = nn.Linear(width, attention_dim, bias=False)
            self.value = nn.Linear(width, attention_dim, bias=False)
            self.readout = nn.Linear(width, attention_dim, bias=False)
        elif interaction == "dot":
            self.query = nn.Linear(width, pair_dim, bias=False)
        else:
            raise ValueError(f"Unknown disease interaction: {interaction}")
        self.query_scale = math.sqrt(self.query.out_features)
        self.pair_residual_dim = pair_residual_dim
        if pair_residual_dim:
            # Keep pretraining's random stream comparable when toggling the residual.
            with torch.random.fork_rng(devices=[]):
                self.residual_query = nn.Linear(width, pair_residual_dim, bias=False)
                self.residual_pair = nn.Linear(pair_dim, pair_residual_dim, bias=False)
            nn.init.zeros_(self.residual_query.weight)
        self.soft_neighbors = soft_neighbors
        if soft_neighbors:
            self.soft_neighbor_weight = nn.Parameter(torch.zeros(2))
        # Feature order (see EvidenceBatch.block):
        #   base: neighbor support, gene-neighbor support, coverage, gain, availability;
        #   extra: KG-linked drug count, both linked, log(1 + pair training count);
        #   drug: comorbidity and gene-neighbor drug support (sum, product, min),
        #         drug training count (sum, product);
        #   network: proximity (sum, product), target separation
        #            (version 1 also: both in network, a duplicate of availability);
        #   compat: neighbor co-usage (comorbidity, gene), log(1 + co-usage count),
        #           target Jaccard, network-neighborhood Jaccard.
        # Sums start positive so the evidence counts from the first step.
        self.extra_evidence = extra_evidence
        self.drug_evidence = drug_evidence
        self.network_evidence = network_evidence
        initial = [1.0, 1.0, 1.0, 1.0, 0.0]
        initial += [1.0, 1.0, 1.0] if extra_evidence else []
        initial += [1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0] if drug_evidence else []
        if network_evidence:
            initial += [1.0, 0.0, 0.0] + ([0.0] if evidence_version == 1 else [])
        initial += [1.0, 1.0, 1.0, 0.0, 0.0] if compat_evidence else []
        assert len(initial) == feature_count(extra_evidence, drug_evidence, network_evidence,
                                             compat_evidence, evidence_version)
        self.evidence_weight = nn.Parameter(torch.tensor(initial))
        # Weight of the frozen coarse (S2) score inside the full-space objective.
        self.coarse_weight = nn.Parameter(torch.ones(()))
        if fusion not in ("linear", "mlp"):
            raise ValueError(f"Unknown evidence fusion: {fusion}")
        self.fusion = fusion
        if fusion == "mlp":
            features = len(initial)
            with torch.random.fork_rng(devices=[]):
                # Per-disease gate on each evidence weight: 2 * sigmoid(0) = 1 at start.
                self.evidence_gate = nn.Linear(CONTEXT_FEATURES, features)
                # Residual MLP over evidence, both score parts and disease context.
                self.fusion_mlp = nn.Sequential(
                    nn.Linear(features + 2 + CONTEXT_FEATURES, fusion_hidden), nn.GELU(),
                    nn.Linear(fusion_hidden, 1))
            nn.init.zeros_(self.evidence_gate.weight)
            nn.init.zeros_(self.evidence_gate.bias)
            nn.init.zeros_(self.fusion_mlp[-1].weight)
            nn.init.zeros_(self.fusion_mlp[-1].bias)

    def scalar_parameters(self):
        """Few-element mixing weights that need a larger learning rate than projections."""
        params = [self.evidence_weight, self.coarse_weight]
        if self.soft_neighbors:
            params.append(self.soft_neighbor_weight)
        return params

    def combine(self, coarse, interaction, features, disease_context):
        """Final pair score from the coarse sum, the learned interaction and evidence.

        coarse, interaction: (diseases, pairs); features: (diseases, pairs, K);
        disease_context: (diseases, CONTEXT_FEATURES)."""
        if self.fusion == "linear":
            evidence = features @ self.evidence_weight
            return self.coarse_weight * coarse + interaction + evidence
        weights = self.evidence_weight * 2 * self.evidence_gate(disease_context).sigmoid()
        evidence = (features @ weights[:, :, None]).squeeze(-1)
        # Score inputs enter as fixed features: their gradients stay on the linear path,
        # which keeps the blockwise pair-base gradient in the trainer exact.
        signed_log = lambda x: x.sign() * x.abs().log1p()
        width = features.shape[1]
        x = torch.cat((features, signed_log(coarse.detach())[..., None],
                       signed_log(interaction.detach())[..., None],
                       disease_context[:, None].expand(-1, width, -1)), dim=-1)
        return (self.coarse_weight * coarse + interaction + evidence
                + self.fusion_mlp(x).squeeze(-1))

    def encode_sets(self, initial, set_inputs=None):
        """Set-encoder representation of every drug and disease, in node-id order."""
        tokens, slots, mask = ((self.set_token_ids, self.set_slot_ids, self.set_mask)
                               if set_inputs is None else set_inputs)
        entities = len(tokens)
        chunk = self.set_chunk if self.set_chunk else entities
        parts = []
        for start in range(0, entities, chunk):
            stop = min(entities, start + chunk)
            ids = tokens[start:stop]
            parts.append(self.set_encoder(initial[start:stop], initial[ids],
                                          slots[start:stop],
                                          mask[start:stop]))
        return torch.cat(parts)

    def encode(self, edges, set_inputs=None):
        initial = torch.cat([table.weight for table in self.embeddings], dim=0)
        x = initial
        for layer in self.graph:
            x = layer(x, edges)
        x = x + initial
        if self.set_encoder is not None:
            entities = len(self.set_token_ids)
            x = torch.cat((x[:entities] + self.encode_sets(initial, set_inputs), x[entities:]))
        return x[:self.drug_count], x[self.drug_count:self.drug_count + self.disease_count]

    def single(self, disease, drug):
        return self.s2(torch.cat((disease, drug, disease * drug), dim=-1)).squeeze(-1)

    def pair(self, a, b):
        return self.pair_encoder(torch.cat((a + b, a * b, (a - b).abs()), dim=-1))

    @staticmethod
    def mix_drugs(logit_i, logit_j, value_i, value_j):
        """Two-key softmax, followed by the disease-specific value readout."""
        weight = (logit_i - logit_j).sigmoid()
        return torch.lerp(value_j, value_i, weight)

    def fine_context(self, diseases, drugs, prototypes=None):
        """Compute the small disease/drug tables once per disease batch."""
        q = self.query(diseases)
        if self.interaction == "dot":
            context = ()
            pair_query = q / self.query_scale
        else:
            logits = (q @ self.key(drugs).T) / self.query_scale
            values = self.readout(diseases) @ self.value(drugs).T
            context = (logits, values)
            pair_query = None
        if self.pair_residual_dim:
            # Fold W_z into the disease query to reuse frozen pair embeddings.
            residual = (self.residual_query(diseases) @ self.residual_pair.weight
                        / math.sqrt(self.pair_residual_dim))
            pair_query = residual if pair_query is None else pair_query + residual
        if pair_query is not None:
            context += (pair_query,)
        if self.soft_neighbors:
            context += ((prototypes * self.soft_neighbor_weight[None, :, None]).sum(1),)
        return context

    def interaction_block(self, context, z, i, j, inverse_norm):
        if self.interaction == "cross-attention":
            logits, values, *context = context
            score = self.mix_drugs(logits[:, i], logits[:, j], values[:, i], values[:, j])
        else:
            score = 0.0
        if self.interaction == "dot" or self.pair_residual_dim:
            score = score + context[0] @ z.T
        if self.soft_neighbors:
            score = score + (context[-1] @ z.T) * inverse_norm
        return score

    def freeze_for_full_space(self):
        if self.set_encoder is not None:
            self.set_encoder.requires_grad_(False)
        for module in (self.embeddings, self.graph, self.pair_encoder, self.s2):
            module.requires_grad_(False)
        self.eval()
