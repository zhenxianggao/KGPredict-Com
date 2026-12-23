"""List the filtered rank of every test (disease, drug1, drug2) record.

Loads a checkpoint, scores the full drug-pair space of every test disease and writes
one CSV row per record, sorted by disease and then by rank. See Trainer.list_ranks for
the three rank columns. Any main.py option (e.g. --pair-chunk, --disease-batch,
--filter-train, --device) can be passed and is forwarded.

    python list_test_ranks.py --data-dir ./data_cross_1 --schema cross_1.json \
        --checkpoint ../KG_extend_2/outputs_cross_2_set/best.pt \
        --output outputs_cross_2_set_eval/test_record_ranks.csv
"""

import argparse
import csv
import logging
from pathlib import Path

import numpy as np

from main import build, parse_args

COLUMNS = ("disease_id", "disease_name", "drug1_id", "drug1_name", "drug2_id", "drug2_name",
           "group", "score", "rank_group", "rank_filtered", "rank_no_seen", "rank_raw",
           "positives", "negatives_filtered", "negatives_no_seen", "candidates_raw")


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
    own.add_argument("--split", choices=("test", "val"), default="test")
    own.add_argument("--output", type=Path,
                     help="CSV path; default <output-dir>/<split>_record_ranks.csv")
    own.add_argument("-h", "--help", action="store_true")
    mine, rest = own.parse_known_args()
    if mine.help:
        own.print_help()
        print("\nAll other options are main.py options; see python main.py --help.")
        return
    args = parse_args(["--mode", "eval", *rest])
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        force=True)
    data, _, trainer, _, _ = build(args)
    trainer.prepare()
    rows = trainer.list_ranks(mine.split)

    names = load_names(args.data_dir)
    drugs, diseases = data.ids["drug"], data.ids["disease"]
    i, j = np.triu_indices(data.n_drugs, k=1)
    rows.sort(key=lambda r: (diseases[r["disease"]], r["rank_group"]))
    output = mine.output or args.output_dir / f"{mine.split}_record_ranks.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS)
        writer.writeheader()
        for r in rows:
            disease, a, b = diseases[r["disease"]], drugs[i[r["pair"]]], drugs[j[r["pair"]]]
            writer.writerow({"disease_id": disease, "disease_name": names.get(disease, ""),
                             "drug1_id": a, "drug1_name": names.get(a, ""),
                             "drug2_id": b, "drug2_name": names.get(b, ""),
                             **{k: r[k] for k in COLUMNS if k in r}})
    groups = {}
    for r in rows:
        groups.setdefault(r["group"], []).append(r["rank_group"])
    summary = ", ".join(f"{g}: n={len(v)} median rank={int(np.median(v))}"
                        for g, v in sorted(groups.items()))
    logging.info("wrote %s rows to %s (%s)", len(rows), output, summary)


if __name__ == "__main__":
    main()
