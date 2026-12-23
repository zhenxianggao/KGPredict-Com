"""Typed KG loading and split metadata. Relation semantics come from the schema."""

import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
DEFAULT_DATA = ROOT / "data_cross_1"
ROLE_TYPES = {
    "disease_neighbors": ("disease", "disease"),
    "disease_gene": ("disease", "gene"),
    "drug_gene": ("drug", "gene"),
    "drug_disease_positive": ("drug", "disease"),
}


def pair_id(i, j, n):
    """Row-major upper triangle, with i < j."""
    return i * (2 * n - i - 1) // 2 + j - i - 1


def load_ids(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(dict.fromkeys(row[0].strip() for row in csv.reader(handle)
                                  if row and row[0].strip()))


class Dataset:
    def __init__(self, directory, schema_path=None):
        self.directory = Path(directory).resolve()
        if schema_path is None and self.directory == DEFAULT_DATA.resolve():
            schema_path = ROOT / "cross_1.json"
        self.schema = (json.loads(Path(schema_path).read_text(encoding="utf-8"))
                       if schema_path else {})
        entity_files = self.schema.get("entities")
        if entity_files is None:
            entity_files = {path.stem[:-4]: path.name
                            for path in sorted(self.directory.glob("*_ids.csv"))}
        if not {"drug", "disease"} <= entity_files.keys():
            raise ValueError("The schema requires drug and disease entity lists")

        self.ids = {kind: load_ids(self.directory / filename)
                    for kind, filename in entity_files.items()}
        if len(self.ids["drug"]) < 2 or not self.ids["disease"]:
            raise ValueError("At least two drugs and one disease are required")
        node_type = {}
        for kind, ids in self.ids.items():
            for node in ids:
                if node in node_type:
                    raise ValueError(f"Node {node!r} belongs to multiple entity types")
                node_type[node] = kind

        kg_path = self.directory / self.schema.get("kg", "KG.csv")
        columns = self.schema.get("columns", {
            "source": "node1", "relation": "relation", "target": "node2"
        })
        unknown = set()
        graph_relations = set()
        with kg_path.open(encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            if not set(columns.values()) <= set(reader.fieldnames or ()):
                raise ValueError(f"KG columns do not match the schema: {kg_path}")
            for row in reader:
                a, rel, b = ((row[columns[key]] or "").strip()
                             for key in ("source", "relation", "target"))
                if a and rel and b:
                    graph_relations.add(rel)
                    unknown.update(node for node in (a, b) if node not in node_type)
        if unknown:
            self.ids.setdefault("other", []).extend(sorted(unknown))
            node_type.update(dict.fromkeys(unknown, "other"))

        self.types = ["drug", "disease"] + sorted(self.ids.keys() - {"drug", "disease"})
        self.offset = {}
        self.local = {}
        offset = 0
        for kind in self.types:
            self.offset[kind] = offset
            self.local[kind] = {node: i for i, node in enumerate(self.ids[kind])}
            offset += len(self.ids[kind])
        self.n_drugs = len(self.ids["drug"])
        self.n_pairs = self.n_drugs * (self.n_drugs - 1) // 2
        self.relations = sorted(graph_relations)
        self.inverse = bool(self.schema.get("add_inverse", True))
        self.n_relations = len(self.relations) * (2 if self.inverse else 1)
        relation_id = {rel: i for i, rel in enumerate(self.relations)}
        self.roles = {role: set() for role in ROLE_TYPES}
        bindings = defaultdict(list)
        configured_roles = self.schema.get("roles", {})
        if configured_roles.keys() - ROLE_TYPES.keys():
            raise ValueError(f"Unknown evidence roles: {configured_roles.keys() - ROLE_TYPES.keys()}")
        missing = []
        for role, rules in configured_roles.items():
            for rule in rules:
                rel = rule["relation"]
                direction = rule.get("direction", "forward")
                if direction not in {"forward", "reverse", "both"}:
                    raise ValueError(f"Invalid direction for {role}: {direction}")
                if rel not in graph_relations:
                    missing.append((role, rel))
                else:
                    bindings[rel].append((role, direction))
        self.missing_bindings = missing
        matching = set()

        edges = {rel: [[], []] for rel in self.relations}
        with kg_path.open(encoding="utf-8-sig", newline="") as handle:
            for row in csv.DictReader(handle):
                a, rel, b = ((row[columns[key]] or "").strip()
                             for key in ("source", "relation", "target"))
                if not (a and rel and b):
                    continue
                a_type, b_type = node_type[a], node_type[b]
                i = self.local[a_type][a]
                j = self.local[b_type][b]
                edges[rel][0].append(i + self.offset[a_type])
                edges[rel][1].append(j + self.offset[b_type])
                for role, direction in bindings[rel]:
                    types = ROLE_TYPES[role]
                    if direction in ("forward", "both") and (a_type, b_type) == types:
                        self.roles[role].add((i, j))
                        matching.add((rel, role, direction))
                    if direction in ("reverse", "both") and (b_type, a_type) == types:
                        self.roles[role].add((j, i))
                        matching.add((rel, role, direction))

        for rel, rules in bindings.items():
            self.missing_bindings.extend((role, rel) for role, direction in rules
                                         if (rel, role, direction) not in matching)

        self.edges = []
        for rel, (src, dst) in edges.items():
            edge = np.array([src, dst], dtype=np.int64)
            self.edges.append((relation_id[rel], 0, edge))
            if self.inverse:
                self.edges.append((relation_id[rel] + len(self.relations), 1, edge[::-1].copy()))
        self.edge_count = sum(edge.shape[1] for _, _, edge in self.edges)

        self.splits = {}
        self.by_disease = {}
        for split in ("train", "val", "test"):
            rows = set()
            path = self.directory / self.schema.get("splits", {}).get(split, f"pair_{split}.csv")
            with path.open(encoding="utf-8-sig", newline="") as handle:
                for row in csv.DictReader(handle):
                    d = self.local["disease"].get(row["disease_id"].strip())
                    i = self.local["drug"].get(row["drug1_id"].strip())
                    j = self.local["drug"].get(row["drug2_id"].strip())
                    if d is not None and i is not None and j is not None and i != j:
                        rows.add((d, min(i, j), max(i, j)))
            self.splits[split] = np.asarray(sorted(rows), dtype=np.int64).reshape(-1, 3)
            buckets = defaultdict(list)
            for d, i, j in sorted(rows):
                buckets[d].append(pair_id(i, j, self.n_drugs))
            self.by_disease[split] = {d: np.asarray(p, dtype=np.int64) for d, p in buckets.items()}
        if not all(len(self.splits[split]) for split in self.splits):
            raise ValueError("Train, validation and test must each contain valid combinations")
        # The same labels grouped the other way round, for the drug-pair task: one
        # unordered drug pair maps to the diseases it is recorded for.
        self.by_pair = {}
        for split, rows in self.splits.items():
            buckets = defaultdict(list)
            for d, i, j in rows:
                buckets[pair_id(i, j, self.n_drugs)].append(int(d))
            self.by_pair[split] = {p: np.asarray(sorted(v), dtype=np.int64)
                                   for p, v in buckets.items()}
        # Diseases that carry a label in any split: the candidate set for disease ranking.
        self.label_diseases = np.asarray(
            sorted({int(d) for rows in self.splits.values() for d in rows[:, 0]}),
            dtype=np.int64)
        # Model selection uses the provided validation split; every training record stays
        # in training.
        self.train_pairs = np.unique(pair_id(*self.splits["train"][:, 1:].T, self.n_drugs))

        digest = hashlib.sha256()
        digest.update(json.dumps([self.schema, self.ids, self.relations],
                                 sort_keys=True).encode())
        with kg_path.open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
        for split in self.splits.values():
            digest.update(np.asarray([len(split)], dtype="<i8").tobytes())
            digest.update(split.astype("<i8", copy=False).tobytes())
        self.fingerprint = digest.hexdigest()

    def set_inputs(self, max_tokens, edges=None):
        """Typed neighbor tokens for every drug and disease, for the set encoder.

        Each drug/disease gets up to `max_tokens` KG neighbors, drawn round-robin across
        the relation slots it actually has so no single relation crowds the others out,
        and within a slot the lowest-degree (most specific) neighbors come first. Slot ids
        match the encoder's relation ids, so a forward and an inverse edge are different
        slots. Returns (tokens, slots, mask), each (n_drugs + n_diseases, max_tokens);
        tokens hold global node ids and mask marks the real ones."""
        # Compute degrees and membership from the same fold-specific graph.
        edges = self.edges if edges is None else edges
        entities = self.n_drugs + len(self.ids["disease"])
        total = sum(len(ids) for ids in self.ids.values())
        degree = np.zeros(total, dtype=np.int64)
        for _, _, edge in edges:
            np.add.at(degree, edge[1], 1)
        sources, targets, slot_ids = [], [], []
        for rel, _, edge in edges:
            keep = edge[0] < entities
            sources.append(edge[0][keep])
            targets.append(edge[1][keep])
            slot_ids.append(np.full(int(keep.sum()), rel, dtype=np.int64))
        if not any(x.size for x in sources):
            return (np.zeros((entities, max_tokens), dtype=np.int64),
                    np.zeros((entities, max_tokens), dtype=np.int64),
                    np.zeros((entities, max_tokens), dtype=bool))
        src = np.concatenate(sources)
        dst = np.concatenate(targets)
        slot = np.concatenate(slot_ids)
        # Drop duplicate (entity, slot, neighbor) triples, then order within each
        # (entity, slot) group by neighbor degree so specific neighbors come first.
        keys = np.stack((src, slot, dst))
        _, unique = np.unique(keys, axis=1, return_index=True)
        src, dst, slot = src[unique], dst[unique], slot[unique]
        order = np.lexsort((degree[dst], slot, src))
        src, dst, slot = src[order], dst[order], slot[order]
        # depth = rank of the neighbor inside its (entity, slot) group.
        group_start = np.r_[True, (src[1:] != src[:-1]) | (slot[1:] != slot[:-1])]
        starts = np.flatnonzero(group_start)
        depth = np.arange(len(src)) - np.repeat(starts, np.diff(np.r_[starts, len(src)]))
        # Round-robin across slots: lower depth first, then slot order.
        order = np.lexsort((slot, depth, src))
        src, dst, slot = src[order], dst[order], slot[order]
        entity_start = np.flatnonzero(np.r_[True, src[1:] != src[:-1]])
        rank = np.arange(len(src)) - np.repeat(
            entity_start, np.diff(np.r_[entity_start, len(src)]))
        take = rank < max_tokens
        tokens = np.zeros((entities, max_tokens), dtype=np.int64)
        slots = np.zeros((entities, max_tokens), dtype=np.int64)
        mask = np.zeros((entities, max_tokens), dtype=bool)
        tokens[src[take], rank[take]] = dst[take]
        slots[src[take], rank[take]] = slot[take]
        mask[src[take], rank[take]] = True
        return tokens, slots, mask

    def summary(self):
        return {
            "data_dir": str(self.directory),
            "entities": {kind: len(ids) for kind, ids in self.ids.items()},
            "relations": self.relations,
            "edge_count": self.edge_count,
            "pairs_per_disease": self.n_pairs,
            "evidence_edges": {role: len(edges) for role, edges in self.roles.items()},
            "missing_bindings": self.missing_bindings,
            "splits": {s: {"triplets": len(rows), "diseases": len(self.by_disease[s])}
                       for s, rows in self.splits.items()},
        }
