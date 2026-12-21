"""Train one model and optionally cluster and evaluate its embedding."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory


def checksum(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def input_checksums(args):
    paths = {"s1_adata_rna.h5ad": args.rna, "s1_adata_atac.h5ad": args.atac}
    if args.mask:
        paths["me13_mask.tsv"] = args.mask
    expected = None
    if args.verify_inputs:
        expected = json.loads(args.verify_inputs.read_text())["source_sha256"]
    hashes = {}
    for name, path in paths.items():
        if not path.is_file():
            raise ValueError(f"Missing input file: {path}")
        hashes[name] = checksum(path)
        if expected is not None and hashes[name] != expected[name]:
            raise ValueError(f"Input checksum mismatch for {name}: {path}")
    return hashes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--rna", type=Path, required=True, help="RNA count matrix in AnnData format"
    )
    parser.add_argument(
        "--atac",
        type=Path,
        required=True,
        help="Paired ATAC count matrix in AnnData format",
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="New output directory"
    )
    parser.add_argument("--arm", choices=["full", "off", "shuffle"], default="full")
    parser.add_argument("--seed", type=int, default=2026112001)
    parser.add_argument("--temperature", type=float, default=0.50)
    parser.add_argument("--beta-scale", type=float, default=1)
    parser.add_argument("--second-weight-factor", type=float, default=1)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--epochs", type=int, default=400)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--clusters",
        type=int,
        default=14,
        help="Number of domains for PCA20 and mclust. Use 0 to skip clustering.",
    )
    parser.add_argument(
        "--mask",
        type=Path,
        help="Optional barcode/included/reference TSV for evaluation",
    )
    parser.add_argument(
        "--verify-inputs", type=Path, metavar="PROTOCOL",
        help="Check each supplied input against a protocol JSON before training",
    )
    parser.add_argument(
        "--expected-initial-hash", help="Require a specific parameter hash at initialization"
    )
    args = parser.parse_args()
    if args.clusters < 0:
        parser.error("--clusters must be nonnegative")
    if args.mask and not args.clusters:
        parser.error("--mask requires --clusters")
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    if (
        min(
            args.temperature, args.learning_rate, args.second_weight_factor, args.epochs
        )
        <= 0
        or args.beta_scale < 0
    ):
        parser.error("Invalid training parameters")
    try:
        hashes = input_checksums(args)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(f"Cannot verify inputs: {exc}")
    if args.device == "cpu":
        # Use a fixed reduction order for CPU preprocessing and training.
        import os
        for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                     "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS"):
            os.environ[name] = "1"
    train(args, hashes)


def train(args, hashes):
    import numpy as np
    import pandas as pd
    import torch
    from .evaluation import cluster, score
    from .model import apply_ablation, build_model, initial_hash
    from .operators import operators, shuffled_features

    from .preprocess import load_me13

    # SpaMV resets its RNGs at model construction, after preprocessing.
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(1 if args.device == "cpu" else 4)
    data = load_me13(args.rna, args.atac)
    ids = data["barcodes"]
    if (
        ids.ndim != 1
        or not pd.Index(ids).is_unique
        or data["spatial"].shape != (len(ids), 2)
    ):
        raise ValueError("Expected unique spot IDs and matching 2D coordinates")
    for key in ("rna", "second"):
        array = data[key]
        if array.ndim != 2 or len(array) != len(ids) or not np.isfinite(array).all():
            raise ValueError(f"Invalid matrix: {key}")
    op = operators(data["rna"], data["second"], data["spatial"], args.temperature)
    for key in ("qx1", "qx2"):
        op[key] *= args.beta_scale
    features = [op["qx1"], op["qx2"]]
    for key, feature in zip(("rna", "second"), features):
        if feature.shape != data[key].shape:
            raise ValueError(f"Operator dimensions differ for {key}")
    model = build_model(
        data,
        features,
        args.seed,
        args.device,
        args.epochs,
        args.second_weight_factor,
        args.learning_rate,
    )
    initial = initial_hash(model)
    if args.expected_initial_hash and args.expected_initial_hash != initial:
        raise ValueError("Initial model parameters differ from the expected hash")
    shuffled = (
        shuffled_features(op, data, args.seed, args.beta_scale)
        if args.arm == "shuffle"
        else None
    )
    apply_ablation(model, args.arm, shuffled)
    model.model.to(model.device)
    model.train()
    with torch.no_grad():
        embedding = model.get_embedding()
    if embedding.shape != (len(ids), 96) or not np.isfinite(embedding).all():
        raise ValueError("Unexpected embedding")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as tmp:
        dest = Path(tmp) / "results"
        dest.mkdir()
        np.save(dest / "embedding.npy", embedding)
        pd.DataFrame({"barcode": ids}).to_csv(dest / "barcodes.csv", index=False)
        record = dict(
            seed=args.seed,
            arm=args.arm,
            epochs=model.epoch_stage1 + 1,
            temperature=args.temperature,
            beta_scale=args.beta_scale,
            second_weight_factor=args.second_weight_factor,
            learning_rate=args.learning_rate,
            max_epochs=args.epochs,
            device=args.device,
            clusters=args.clusters,
            initial_full_model_hash=initial,
            rna_sha256=hashes["s1_adata_rna.h5ad"],
            atac_sha256=hashes["s1_adata_atac.h5ad"],
            n_spots=len(ids),
        )
        if args.clusters:
            pred = pd.Series(
                cluster(embedding, args.clusters),
                index=pd.Index(ids, name="barcode"),
                name="cluster",
            )
            pred.to_csv(dest / "predictions.csv")
            if args.mask:
                record.update(score(pred, data["spatial"], args.mask))
                record["mask_sha256"] = hashes["me13_mask.tsv"]
        (dest / "metrics.json").write_text(
            json.dumps(record, indent=2, allow_nan=False) + "\n"
        )
        dest.rename(args.output)
    print(args.output)


if __name__ == "__main__":
    main()
