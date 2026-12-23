"""Train or evaluate KG_extend_2_final."""

import argparse
import json
import logging
from pathlib import Path
from time import perf_counter

import torch

from data import Dataset, DEFAULT_DATA, ROOT, pair_id
from evidence import Evidence
from model import Ranker
from trainer import Trainer

LOG = logging.getLogger(__name__)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    p.add_argument("--schema", type=Path)
    p.add_argument("--output-dir", type=Path, default=ROOT / "outputs")
    p.add_argument("--mode", choices=("inspect", "train", "eval", "rank"), default="train")
    p.add_argument("--task", choices=("disease", "drug"), default="disease",
                   help="disease: rank all drug pairs for a disease (full-space "
                        "combination ranking). drug: rank all candidate diseases for a "
                        "drug pair. Training, validation and testing all follow the task")
    p.add_argument("--disease-candidates", choices=("labeled", "all"), default="labeled",
                   help="Drug task candidate diseases: those carrying a label in any "
                        "split, or every disease in the KG")
    p.add_argument("--disease-chunk", type=int, default=512,
                   help="Candidate diseases scored per chunk in the drug task")
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--disease", help="Disease ID for rank mode, disease task")
    p.add_argument("--drug1", help="First drug ID for rank mode, drug task")
    p.add_argument("--drug2", help="Second drug ID for rank mode, drug task")
    p.add_argument("--top", type=int, default=100)
    p.add_argument("--device", default="auto")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--width", type=int, default=64)
    p.add_argument("--pair-dim", type=int, default=64)
    p.add_argument("--interaction", choices=("cross-attention", "dot"),
                   default="cross-attention")
    p.add_argument("--attention-dim", type=int, default=32)
    p.add_argument("--pair-residual-dim", type=int, default=16,
                   help="Disease-conditioned drug-pair residual width; 0 disables it")
    p.add_argument("--soft-neighbors", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--extra-evidence", action=argparse.BooleanOptionalAction, default=True,
                   help="Add KG drug-disease links and leave-one-out pair counts to fine ranking")
    p.add_argument("--drug-evidence", action=argparse.BooleanOptionalAction, default=True,
                   help="Add drug-level neighbor support and drug combination counts")
    p.add_argument("--network-evidence", action=argparse.BooleanOptionalAction, default=True,
                   help="Add gene-network proximity and target separation")
    p.add_argument("--fusion", choices=("mlp", "linear"), default="mlp",
                   help="Evidence fusion: disease-gated weights plus residual MLP, or linear")
    p.add_argument("--fusion-hidden", type=int, default=32)
    p.add_argument("--set-encoder", action=argparse.BooleanOptionalAction, default=True,
                   help="Encode each drug and disease from its typed KG-neighbor set "
                        "with a Transformer, added to the message-passing representation")
    p.add_argument("--set-layers", type=int, default=2)
    p.add_argument("--set-heads", type=int, default=4)
    p.add_argument("--set-tokens", type=int, default=24,
                   help="KG neighbors kept per entity, round-robin across relation slots")
    p.add_argument("--id-dropout", type=float, default=0.15,
                   help="Training chance of hiding an entity's own embedding from its "
                        "set encoder, so cold-start entities rely on their annotations")
    p.add_argument("--set-chunk", type=int, default=4096,
                   help="Entities encoded per set-encoder pass")
    p.add_argument("--network-zscore", action=argparse.BooleanOptionalAction, default=True,
                   help="Score drug-disease network proximity against degree-matched "
                        "random target sets instead of using the raw distance")
    p.add_argument("--network-permutations", type=int, default=50,
                   help="Random target sets per drug for the proximity reference")
    p.add_argument("--compat-evidence", action=argparse.BooleanOptionalAction, default=True,
                   help="Add drug co-usage and target/neighborhood Jaccard compatibility")
    p.add_argument("--novel-weight", type=float, default=2.5,
                   help="Softmax target weight of positives whose pair is in no other training disease")
    p.add_argument("--pair-dropout", type=float, default=0.3,
                   help="Training share of pairs whose exact-pair evidence is hidden")
    p.add_argument("--scalar-l2", type=float, default=1e-3,
                   help="L2 penalty on the evidence weights during full-space training")
    p.add_argument("--full-schedule", choices=("cosine", "constant"), default="cosine")
    p.add_argument("--front-weight", type=float, default=0.25,
                   help="Weight of the head-rank penalty in the full-space loss; 0 disables it")
    p.add_argument("--front-temperature", type=float, default=0.5)
    p.add_argument("--front-target-rank", type=int, default=10,
                   help="Soft rank above which a training positive is penalized")
    p.add_argument("--mask-fraction", type=float, default=0.15,
                   help="Phase 1 fold size: supervised drug-disease edges hidden from the "
                        "encoder while they are predicted; 0 disables masking")
    p.add_argument("--filter-train", choices=("disease", "all"), default="disease",
                   help="Training ground truth removed from evaluation candidates: the "
                        "disease's own training pairs, or every training pair")
    p.add_argument("--layers", type=int, default=2)
    p.add_argument("--composition", choices=("corr", "mult"), default="corr")
    p.add_argument("--edge-chunk", type=int, default=32768)
    p.add_argument("--pair-chunk", type=int, default=32768)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--disease-batch", type=int, default=8)
    p.add_argument("--encoder-every", type=int, default=1,
                   help="Update the KG encoder on every n-th pretraining batch (1 = end to end)")
    p.add_argument("--gene-neighbors", type=int, default=16)
    p.add_argument("--phase1-epochs", type=int, default=5)
    p.add_argument("--phase2-epochs", type=int, default=5)
    p.add_argument("--full-epochs", type=int, default=1)
    p.add_argument("--negatives", type=int, default=5, help="Negatives per pretraining positive")
    p.add_argument("--eval-every", type=int, default=1)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--full-lr", type=float, default=1e-3)
    p.add_argument("--evidence-lr", type=float, default=3e-2,
                   help="Learning rate of the scalar evidence, coarse and neighbor weights")
    args = p.parse_args(argv)
    for name in ("top", "width", "pair_dim", "attention_dim", "layers", "edge_chunk", "pair_chunk",
                 "batch_size", "disease_batch", "encoder_every", "negatives", "fusion_hidden",
                 "front_target_rank", "set_layers", "set_heads", "set_tokens", "set_chunk",
                 "disease_chunk",
                 "network_permutations",
                 "eval_every"):
        if getattr(args, name) < 1:
            p.error(f"--{name.replace('_', '-')} must be positive")
    for name in ("phase1_epochs", "phase2_epochs", "full_epochs", "gene_neighbors",
                 "pair_residual_dim"):
        if getattr(args, name) < 0:
            p.error(f"--{name.replace('_', '-')} must be nonnegative")
    if args.compat_evidence and not args.network_evidence:
        p.error("--compat-evidence needs --network-evidence")
    if not 0 <= args.id_dropout < 1:
        p.error("--id-dropout must be in [0, 1)")
    if args.width % args.set_heads:
        p.error("--width must be divisible by --set-heads")
    if not 0 <= args.mask_fraction < 1:
        p.error("--mask-fraction must be in [0, 1)")
    if args.front_weight < 0 or args.front_temperature <= 0:
        p.error("--front-weight must be nonnegative and --front-temperature positive")
    if not 0 <= args.pair_dropout < 1:
        p.error("--pair-dropout must be in [0, 1)")
    if args.novel_weight <= 0 or args.scalar_l2 < 0:
        p.error("--novel-weight must be positive and --scalar-l2 nonnegative")
    if args.lr <= 0 or args.full_lr <= 0 or args.evidence_lr <= 0:
        p.error("Learning rates must be positive")
    if args.mode in ("eval", "rank") and not args.checkpoint:
        p.error("--checkpoint is required for evaluation and ranking")
    if args.mode == "rank":
        if args.task == "disease" and not args.disease:
            p.error("--disease is required for ranking in the disease task")
        if args.task == "drug" and not (args.drug1 and args.drug2):
            p.error("--drug1 and --drug2 are required for ranking in the drug task")
    return args


def build(args):
    """Dataset, model (from --checkpoint when given) and trainer, as main() uses them."""
    checkpoint = (torch.load(args.checkpoint, map_location="cpu", weights_only=True)
                  if args.checkpoint else None)
    if checkpoint and checkpoint.get("split_config", {}).get("disease_holdout"):
        raise ValueError("This checkpoint was trained with an internal disease holdout, "
                         "which is no longer supported; retrain or use the older code")
    data = Dataset(args.data_dir, args.schema)
    LOG.info("dataset %s", json.dumps(data.summary()))
    LOG.info("task=%s", args.task)
    torch.manual_seed(args.seed)
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu")
                          if args.device == "auto" else args.device)
    config = dict(width=args.width, pair_dim=args.pair_dim, layers=args.layers,
                  edge_chunk=args.edge_chunk, composition=args.composition,
                  interaction=args.interaction, attention_dim=args.attention_dim,
                  pair_residual_dim=args.pair_residual_dim, soft_neighbors=args.soft_neighbors,
                  extra_evidence=args.extra_evidence, drug_evidence=args.drug_evidence,
                  network_evidence=args.network_evidence, fusion=args.fusion,
                  fusion_hidden=args.fusion_hidden, compat_evidence=args.compat_evidence,
                  evidence_version=2, set_encoder=args.set_encoder,
                  set_layers=args.set_layers, set_heads=args.set_heads,
                  set_tokens=args.set_tokens, id_dropout=args.id_dropout,
                  set_chunk=args.set_chunk, network_zscore=args.network_zscore,
                  network_permutations=args.network_permutations)
    if checkpoint:
        if checkpoint["fingerprint"] != data.fingerprint:
            raise ValueError("Checkpoint dataset or schema differs from the current dataset")
        config = dict(checkpoint["model_config"])
        config.setdefault("interaction", "dot")
        config.setdefault("pair_residual_dim", 0)
        config.setdefault("soft_neighbors", False)
        config.setdefault("extra_evidence", False)
        config.setdefault("drug_evidence", False)
        config.setdefault("network_evidence", False)
        config.setdefault("fusion", "linear")
        config.setdefault("compat_evidence", False)
        config.setdefault("evidence_version", 1)
        config.setdefault("set_encoder", False)
        config.setdefault("network_zscore", False)
        config.setdefault("network_permutations", 50)
        args.gene_neighbors = checkpoint["gene_neighbors"]
    model = Ranker(data, **config).to(device)
    if checkpoint:
        state = checkpoint["model"]
        if "s2_weight" in state:
            LOG.info("Loading legacy checkpoint with unweighted S2 score addition")
            state.pop("s2_weight")
        missing, unexpected = model.load_state_dict(state, strict=False)
        if unexpected or set(missing) - {"coarse_weight"}:
            raise RuntimeError(f"Checkpoint mismatch: missing={missing} unexpected={unexpected}")
        if missing:
            LOG.info("Checkpoint has no coarse_weight; using 1.0 (unweighted S2 addition)")
    evidence = Evidence(data, args.gene_neighbors, extra=config["extra_evidence"],
                        drug=config["drug_evidence"], network=config["network_evidence"],
                        compat=config["compat_evidence"], version=config["evidence_version"],
                        device=device, network_zscore=config["network_zscore"],
                        network_permutations=config["network_permutations"],
                        network_seed=args.seed)
    trainer = Trainer(data, model, evidence, args, device)
    return data, model, trainer, config, device


def main():
    args = parse_args()
    handlers = [logging.StreamHandler()]
    if args.mode == "train":
        args.output_dir.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(args.output_dir / "train.log", encoding="utf-8"))
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=handlers, force=True)
    if args.mode == "inspect":
        print(json.dumps(Dataset(args.data_dir, args.schema).summary(), indent=2))
        return
    data, model, trainer, config, device = build(args)
    if args.mode == "rank":
        trainer.prepare()
        if args.task == "drug":
            i = data.local["drug"].get(args.drug1)
            j = data.local["drug"].get(args.drug2)
            if i is None or j is None:
                raise ValueError(f"Drug not found: {args.drug1} / {args.drug2}")
            if i == j:
                raise ValueError("A combination needs two different drugs")
            pair = pair_id(min(i, j), max(i, j), data.n_drugs)
            print(json.dumps(trainer.rank_diseases(int(pair), args.top), indent=2))
            return
        d = data.local["disease"].get(args.disease)
        if d is None:
            raise ValueError(f"Disease not found: {args.disease}")
        print(json.dumps(trainer.rank(d, args.top), indent=2))
        return
    if args.mode == "eval":
        trainer.prepare()
        args.output_dir.mkdir(parents=True, exist_ok=True)
        splits = ["val", "test"]
        # Ranks per record, for re-scoring under other conventions (filtered_rank_eval.py).
        results = {s: trainer.evaluate(s, args.output_dir / f"{s}_ranks.{args.filter_train}.csv")
                   for s in splits}
        print(json.dumps(results, indent=2))
        return

    best = -float("inf")
    best_path = args.output_dir / "best.pt"
    metrics_path = args.output_dir / "metrics.json"
    best_metrics = None

    def evaluate(split, stage, epoch, ranks_path=None):
        start = perf_counter()
        LOG.info("evaluation start split=%s stage=%s epoch=%s task=%s scope=full-space "
                 "queries=%s candidates=%s average=query filter_train=%s",
                 split, stage, epoch, args.task,
                 len(data.by_pair[split]) if args.task == "drug"
                 else len(data.by_disease[split]),
                 len(trainer.candidates) if args.task == "drug" else data.n_pairs,
                 args.filter_train)
        metrics = trainer.evaluate(split, ranks_path)
        LOG.info("evaluation complete split=%s stage=%s epoch=%s seconds=%.2f metrics=%s",
                 split, stage, epoch, perf_counter() - start, json.dumps(metrics))
        return metrics

    def validate(stage, epoch, prepare):
        nonlocal best, best_metrics
        if prepare:
            trainer.prepare()
        pending_ranks = args.output_dir / "val_ranks.last.csv"
        metrics = evaluate("val", stage, epoch, pending_ranks)
        score = metrics["all"]["MRR"]
        if score <= best:
            LOG.info("checkpoint unchanged stage=%s epoch=%s val_MRR=%.8f best_val_MRR=%.8f",
                     stage, epoch, score, best)
            return
        temp = best_path.with_suffix(".tmp")
        torch.save({"model": model.state_dict(), "model_config": config,
                    "selection_split": "val", "gene_neighbors": args.gene_neighbors,
                    "vocab": {"entities": data.ids, "types": data.types,
                              "relations": data.relations, "add_inverse": data.inverse},
                    "fingerprint": data.fingerprint, "stage": stage, "epoch": epoch,
                    "validation": metrics}, temp)
        temp.replace(best_path)
        LOG.info("checkpoint updated stage=%s epoch=%s val_MRR=%.8f previous_best=%.8f path=%s",
                 stage, epoch, score, best, best_path)
        best = score
        best_metrics = {"selected_stage": stage, "selected_epoch": epoch,
                        "selection_split": "val", "val": metrics}
        pending_ranks.replace(args.output_dir / "val_ranks.csv")
        best_metrics["test"] = evaluate("test", stage, epoch, args.output_dir / "test_ranks.csv")
        temp_metrics = metrics_path.with_suffix(".tmp")
        temp_metrics.write_text(json.dumps(best_metrics, indent=2) + "\n", encoding="utf-8")
        temp_metrics.replace(metrics_path)

    trainer.pretrain(1, args.phase1_epochs)
    trainer.pretrain(2, args.phase2_epochs)
    if not args.full_epochs:
        validate("pretraining", 0, prepare=True)
    for epoch in trainer.full_epochs():
        if epoch % args.eval_every == 0 or epoch == args.full_epochs:
            validate("full", epoch, prepare=False)

    LOG.info("training complete best_val_MRR=%.8f checkpoint=%s metrics=%s",
             best, best_path, metrics_path)
    print(json.dumps(best_metrics, indent=2))


if __name__ == "__main__":
    main()
