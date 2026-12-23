"""Full drug-combination ranking for one or more diseases.

Scores all 1,915,903 unordered drug pairs for each given disease with a checkpoint and
writes them best first, one CSV per disease. Any main.py option (e.g. --device,
--pair-chunk) can be passed and is forwarded.

    python rank_disease.py --data-dir ./data_cross_1 --schema cross_1.json \
        --checkpoint ../KG_extend_2/outputs_cross_2_set/best.pt \
        --disease C0001206 --output-dir rankings

Columns: rank, drug1_id, drug1_name, drug2_id, drug2_name, score,
seen_pair (1 if the pair is a positive of any training disease) and label (train / val /
test when the pair is a known positive of THIS disease, else empty).

--exclude decides which pairs are left out before ranking:
  disease (default)  this disease's own training pairs, as main.py --mode rank
  all                every training pair (seen in any training disease)
  none               nothing; every pair is ranked
--top N keeps only the first N rows (default: all).
"""

import argparse
import csv
import logging
from pathlib import Path

import numpy as np

from main import build, parse_args

LOG = logging.getLogger("rank_disease")


def load_names(data_dir):
    path = Path(data_dir) / "ID_NAME.csv"
    if not path.exists():
        return {}
    with open(path, newline="", encoding="utf-8") as handle:
        reader = csv.reader(handle)
        next(reader, None)
        return {row[0]: row[1] for row in reader if len(row) >= 2}


def main():
    own = argparse.ArgumentParser(description=__doc__, add_help=False,
                                  formatter_class=argparse.RawDescriptionHelpFormatter)
    own.add_argument("--disease", nargs="+", required=False, help="Disease ID(s)")
    own.add_argument("--exclude", choices=("disease", "all", "none"), default="disease")
    own.add_argument("--top", type=int, default=0, help="Rows to keep; 0 = all")
    own.add_argument("--output", type=Path,
                     help="CSV path for a single disease; default "
                          "<output-dir>/ranking_<disease>.csv")
    own.add_argument("-h", "--help", action="store_true")
    mine, rest = own.parse_known_args()
    if mine.help or not mine.disease:
        own.print_help()
        print("\nAll other options are main.py options; see python main.py --help.")
        return
    if mine.output and len(mine.disease) > 1:
        own.error("--output takes one disease; use --output-dir for several")
    if mine.top < 0:
        own.error("--top must be nonnegative")
    args = parse_args(["--mode", "eval", *rest])
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        force=True)
    data, _, trainer, _, _ = build(args)
    missing = [x for x in mine.disease if x not in data.local["disease"]]
    if missing:
        raise ValueError(f"Disease not found: {', '.join(missing)}")
    trainer.prepare()

    names = load_names(args.data_dir)
    drug_ids = np.asarray(data.ids["drug"], dtype=object)
    drug_names = np.asarray([names.get(x, "") for x in data.ids["drug"]], dtype=object)
    i, j = np.triu_indices(data.n_drugs, k=1)
    seen = np.zeros(data.n_pairs, dtype=bool)
    seen[np.asarray(data.train_pairs, dtype=np.int64)] = True

    for disease in mine.disease:
        d = data.local["disease"][disease]
        pairs, scores = trainer.full_ranking(d, mine.exclude)
        if mine.top:
            pairs, scores = pairs[:mine.top], scores[:mine.top]
        label = {}
        for split in ("train", "val", "test"):
            for p in data.by_disease[split].get(d, np.empty(0, np.int64)).tolist():
                label.setdefault(p, split)
        output = mine.output or args.output_dir / f"ranking_{disease}.csv"
        output.parent.mkdir(parents=True, exist_ok=True)
        a, b = i[pairs], j[pairs]
        with open(output, "w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(("rank", "drug1_id", "drug1_name", "drug2_id", "drug2_name",
                             "score", "seen_pair", "label"))
            writer.writerows(zip(range(1, len(pairs) + 1), drug_ids[a], drug_names[a],
                                 drug_ids[b], drug_names[b],
                                 (f"{s:.6f}" for s in scores.tolist()),
                                 seen[pairs].astype(np.int8).tolist(),
                                 (label.get(p, "") for p in pairs.tolist())))
        found = {p: r for r, p in enumerate(pairs.tolist(), 1) if p in label}
        summary = ", ".join(f"{label[p]}@{r}" for p, r in sorted(found.items(), key=lambda x: x[1])[:10])
        LOG.info("%s: wrote %s pairs (exclude=%s) to %s; known positives: %s",
                 disease, len(pairs), mine.exclude, output, summary or "none in list")


if __name__ == "__main__":
    main()
