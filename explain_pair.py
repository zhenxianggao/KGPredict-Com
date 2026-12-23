"""Explain one (disease, drug1, drug2) prediction from a checkpoint.

    python explain_pair.py --data-dir ./data_cross_1 --schema cross_1.json \
        --checkpoint ../KG_extend_2/outputs_cross_2_set/best.pt \
        --disease C0001206 --drug1 DB00331 --drug2 DB06663 --gnn \
        --output explanations/C0001206_DB00331_DB06663.json

Prints a readable report and writes the full result as JSON:
  1. ranks of the pair in the disease's full space and the exact score decomposition
     (coarse S2 per drug, pair base, attention, residual, soft neighbors, evidence,
     fusion MLP), with every evidence feature's weight, contribution and occlusion effect;
  2. the KG facts and training labels behind each evidence feature, as paths;
  3. with --gnn: KG facts and 1-2 hop paths that drive the encoder embeddings, ranked by
     gradient and verified by deleting each fact, plus set-encoder token occlusion.
Any main.py option (e.g. --device, --pair-chunk) is forwarded.
"""

import argparse
import json
import logging
import numpy as np
from pathlib import Path

from explain import Explainer
from main import build, parse_args
from rank_disease import load_names


def show(result, top):
    q = result["query"]
    print(f"\n=== {q['disease']}  |  {q['drug1']} + {q['drug2']}  "
          f"[{q['group']}, label={q['label'] or '-'}]")
    s = result["decomposition"]
    r = s["ranks"]
    print(f"score {s['score']:.4f} (ranker: {s['score_check']:.4f})   rank: "
          f"{r['without_own_training_pairs']} (own training pairs removed), "
          f"{r['without_any_training_pair']} (all training pairs removed), of {r['candidates']:,}")
    print("\n-- score parts")
    for k, v in s["parts"].items():
        print(f"  {k:<18} {v:+.4f}")
    print(f"\n-- evidence features (top {top} by occlusion effect)")
    print(f"  {'feature':<36} {'value':>9} {'weight':>8} {'linear':>8} {'occlusion':>10}")
    for f in s["features"][:top]:
        print(f"  {f['feature']:<36} {f['value']:>9.4f} {f['weight']:>8.3f} "
              f"{f['linear_contribution']:>+8.3f} {f['occlusion_effect']:>+10.3f}")
    print("\n-- evidence paths")
    for key, value in result["evidence_paths"].items():
        if not value and value != 0:
            continue
        if isinstance(value, list):
            print(f"  [{key}]")
            for row in value[:top]:
                if isinstance(row, dict):
                    extra = f"{row['share']:.3f}  " if "share" in row else (
                        f"{row['weight']:.3f}  " if "weight" in row else "")
                    print(f"    {extra}{row['path']}")
                else:
                    print(f"    {row}")
        elif key == "network":
            print("  [network]")
            for k, v in value.items():
                if isinstance(v, dict) and "closest_paths" in v:
                    print(f"    {k}: targets in network={v['targets_in_network']}, "
                          f"mean closest distance={v.get('mean_closest_distance', float('nan')):.2f}")
                    for path in v["closest_paths"][:3]:
                        print(f"      d={path['distance']}  {path['path']}")
                else:
                    print(f"    {k}: {v}")
        else:
            print(f"  [{key}] {value}")
    if "embedding" in result:
        e = result["embedding"]
        print(f"\n-- embedding attribution ({e['weighted_facts']:,} KG facts around the query, exact; score {e['score_with_edge_weights']:.4f})")
        print("  KG facts (removal effect on score):")
        for row in e["facts"][:top]:
            effect = row.get("removal_effect", row["gradient_estimate"])
            print(f"    {effect:+.4f}  {row['fact']}")
        print("  paths to the query entities:")
        for row in e["paths"][:top]:
            print(f"    {row['estimated_effect']:+.4f}  {row['path']}")
        for entity, rows in e["set_encoder_tokens"].items():
            print(f"  set-encoder tokens of {entity}:")
            for row in rows[:5]:
                print(f"    {row['removal_effect']:+.4f}  {row['token']}")


def main():
    own = argparse.ArgumentParser(description=__doc__, add_help=False,
                                  formatter_class=argparse.RawDescriptionHelpFormatter)
    own.add_argument("--disease")
    own.add_argument("--drug1")
    own.add_argument("--drug2")
    own.add_argument("--gnn", action="store_true",
                     help="Also attribute the encoder embeddings to KG facts (slower)")
    own.add_argument("--no-verify", action="store_true",
                     help="With --gnn, skip deleting the top facts to verify them")
    own.add_argument("--top", type=int, default=10, help="Rows per section")
    own.add_argument("--output", type=Path, help="JSON path for the full result")
    own.add_argument("-h", "--help", action="store_true")
    mine, rest = own.parse_known_args()
    if mine.help or not (mine.disease and mine.drug1 and mine.drug2):
        own.print_help()
        print("\nAll other options are main.py options; see python main.py --help.")
        return
    args = parse_args(["--mode", "eval", *rest])
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        force=True)
    data, model, trainer, _, _ = build(args)
    d = data.local["disease"].get(mine.disease)
    a = data.local["drug"].get(mine.drug1)
    b = data.local["drug"].get(mine.drug2)
    if d is None or a is None or b is None:
        raise ValueError(f"Not found: disease={mine.disease} drug1={mine.drug1} drug2={mine.drug2}")
    if a == b:
        raise ValueError("A combination needs two different drugs")
    a, b = min(a, b), max(a, b)
    trainer.prepare()
    explainer = Explainer(data, model, trainer, trainer.evidence, load_names(args.data_dir))

    from data import pair_id
    p = int(pair_id(a, b, data.n_drugs))
    label = next((s for s in ("train", "val", "test")
                  if p in set(np.asarray(data.by_disease[s].get(d, [])).tolist())), "")
    result = {"query": {"disease": explainer.label("disease", d),
                        "drug1": explainer.label("drug", a),
                        "drug2": explainer.label("drug", b),
                        "group": "seen_pair" if p in trainer.pair_known else "unseen_pair",
                        "label": label}}
    result["decomposition"] = explainer.decompose(d, a, b)
    result["evidence_paths"] = explainer.evidence_paths(d, a, b, top=mine.top)
    if mine.gnn:
        result["embedding"] = explainer.embedding_attribution(
            d, a, b, top_facts=mine.top * 2, top_paths=mine.top, verify=not mine.no_verify)
    show(result, mine.top)
    if mine.output:
        mine.output.parent.mkdir(parents=True, exist_ok=True)
        mine.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n",
                               encoding="utf-8")
        logging.info("wrote %s", mine.output)


if __name__ == "__main__":
    main()
