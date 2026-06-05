# -*- coding:utf-8 -*-
import argparse
import os
import shutil
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch import optim
from torch.utils.data import DataLoader
import yaml


# --------------------------------------------------------------------------------------
# Path setup
# --------------------------------------------------------------------------------------
ORIGINAL_CWD = Path.cwd()
MODEL_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = MODEL_DIR.parent

sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(MODEL_DIR))

os.chdir(MODEL_DIR)

from config import load, set_config
from model_factory import build_model
from models import diy_loss
from data.domain_train_data import (
    domain_dataset,
    domain_batchSampler,
    domain_collate_fn,
)
from domain_adversarial import DomainClassifier
from contrastive_loss import BatchStructuredContrastiveLoss
# --------------------------------------------------------------------------------------
# Main training
# --------------------------------------------------------------------------------------
def run_training(args):
    protocol_path = resolve_path(args.protocol)
    protocol = load_yaml(protocol_path)
    exp = select_experiment(protocol, args.exp)

    seed_name = args.seed if args.seed is not None else load("seed")
    run_name = args.run_name if args.run_name is not None else make_run_name(exp["name"], seed_name)

    print("=" * 100)
    print("TPDF-Net WDA+CDC protocol training")
    print("=" * 100)
    print("Protocol file:", protocol_path)
    print("Protocol:", protocol["protocol_name"])
    print("Experiment:", exp["name"])
    print("Type:", exp["type"])
    print("Train domains:", exp["train_domains"])
    print("Eval domains:", exp["eval_domains"])
    print("Test domain:", exp["test_domain"])
    print("Run name:", run_name)
    print("=" * 100)

    domain_to_id = build_domain_to_id(exp)
    print("Source-domain to id:", domain_to_id)

    batch_size = args.batch_size if args.batch_size is not None else load("batch_size")
    gen = args.gen if args.gen is not None else load("gen")
    forge = args.forge if args.forge is not None else load("forge")
    lr = args.lr if args.lr is not None else load("lr")
    margin = args.margin if args.margin is not None else load("margin")
    total_epoch = args.epochs if args.epochs is not None else load("total_epoch")

    print("-" * 100)
    print("Training hyperparameters")
    print("  batch_size:", batch_size)
    print("  gen:", gen)
    print("  forge:", forge)
    print("  lr:", lr)
    print("  margin:", margin)
    print("  total_epoch:", total_epoch)
    print("  model_variant:", load("model_variant"))

    print("  lambda_domain:", args.lambda_domain)
    print("  grl_lambda:", args.grl_lambda)
    print("  da_warmup_epochs:", args.da_warmup_epochs)
    print("  da_schedule:", args.da_schedule)

    print("  lambda_cdc:", args.lambda_cdc)
    print("  cdc_temperature:", args.cdc_temperature)
    print("  cdc_warmup_epochs:", args.cdc_warmup_epochs)
    print("  cdc_schedule:", args.cdc_schedule)
    print("-" * 100)

    train_samples, train_loader = build_loader(
        files=exp["train_files"],
        domain_to_id=domain_to_id,
        batch_size=batch_size,
        gen=gen,
        forge=forge,
        verbose=True,
    )

    eval_samples, eval_loader = build_loader(
        files=exp["eval_files"],
        domain_to_id=domain_to_id,
        batch_size=batch_size,
        gen=gen,
        forge=forge,
        verbose=True,
    )

    set_config("num_writer", len(train_samples.trainKeys))
    set_config("batch_size", batch_size)
    set_config("gen", gen)
    set_config("forge", forge)
    set_config("lr", lr)
    set_config("margin", margin)
    set_config("total_epoch", total_epoch)
    set_config("seed", seed_name)

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    print("Device:", device)

    torch.autograd.set_detect_anomaly(args.detect_anomaly)

    model = build_model(12, load("num_writer"))
    model.apply(init_weights)
    model.to(device)

    embedding_dim = infer_embedding_dim(model, train_loader, device)
    print("Embedding dim:", embedding_dim)

    num_domains = len(domain_to_id)
    print("Number of source domains:", num_domains)

    domain_classifier = DomainClassifier(
        input_dim=embedding_dim,
        num_domains=num_domains,
        hidden_dim=args.domain_hidden_dim,
        dropout=args.domain_dropout,
        grl_lambda=args.grl_lambda,
    )
    domain_classifier.apply(init_weights)
    domain_classifier.to(device)

    triplet_criterion = diy_loss.TripleLoss(batch_size, gen, forge)

    contrastive_criterion = BatchStructuredContrastiveLoss(
        batch_size=batch_size,
        gen=gen,
        forge=forge,
        temperature=args.cdc_temperature,
    )

    optimizer = optim.Adam(
        list(model.parameters()) + list(domain_classifier.parameters()),
        lr=lr,
    )

    seed_dir = MODEL_DIR / "seeds" / run_name
    if args.overwrite and seed_dir.exists():
        shutil.rmtree(seed_dir)
    seed_dir.mkdir(parents=True, exist_ok=True)

    log_path = seed_dir / "train_log.txt"

    best_val_acc = -1.0
    best_epoch = -1
    patience_counter = 0

    print("=" * 100)
    print("Start WDA+CDC training")
    print("Save dir:", seed_dir)
    print("=" * 100)

    with open(log_path, "w", encoding="utf-8") as log_f:
        log_f.write(
            "epoch,lambda_domain,lambda_cdc,loss,tri_loss,ce_loss,"
            "domain_loss,cdc_loss,triplet_acc,domain_acc,"
            "val_loss,val_acc,best_val_acc\n"
        )

        for epoch in range(1, total_epoch + 1):
            t0 = time.time()

            lambda_domain_epoch = get_scheduled_lambda(
                epoch=epoch,
                total_epoch=total_epoch,
                base_lambda=args.lambda_domain,
                warmup_epochs=args.da_warmup_epochs,
                schedule=args.da_schedule,
            )

            lambda_cdc_epoch = get_scheduled_lambda(
                epoch=epoch,
                total_epoch=total_epoch,
                base_lambda=args.lambda_cdc,
                warmup_epochs=args.cdc_warmup_epochs,
                schedule=args.cdc_schedule,
            )

            train_metrics = train_one_epoch_wda_cdc(
                model=model,
                domain_classifier=domain_classifier,
                triplet_criterion=triplet_criterion,
                contrastive_criterion=contrastive_criterion,
                optimizer=optimizer,
                loader=train_loader,
                device=device,
                gen=gen,
                forge=forge,
                margin=margin,
                lambda_domain=lambda_domain_epoch,
                lambda_cdc=lambda_cdc_epoch,
            )

            val_loss, val_acc = eval_triplet_epoch(
                model=model,
                criterion=triplet_criterion,
                loader=eval_loader,
                device=device,
                gen=gen,
                forge=forge,
                margin=margin,
            )

            improved = val_acc > best_val_acc + args.min_delta

            if improved:
                best_val_acc = val_acc
                best_epoch = epoch
                patience_counter = 0

                save_checkpoint(
                    path=seed_dir / "model_params.pth",
                    model=model,
                    domain_classifier=domain_classifier,
                    optimizer=optimizer,
                    epoch=epoch,
                    train_metrics=train_metrics,
                    val_loss=val_loss,
                    val_acc=val_acc,
                    exp=exp,
                    domain_to_id=domain_to_id,
                    args=args,
                )
            else:
                patience_counter += 1

            if epoch % args.save_every == 0:
                save_checkpoint(
                    path=seed_dir / f"model_epoch{epoch}.pth",
                    model=model,
                    domain_classifier=domain_classifier,
                    optimizer=optimizer,
                    epoch=epoch,
                    train_metrics=train_metrics,
                    val_loss=val_loss,
                    val_acc=val_acc,
                    exp=exp,
                    domain_to_id=domain_to_id,
                    args=args,
                )

            elapsed = time.time() - t0

            msg = (
                f"epoch:[{epoch}/{total_epoch}] "
                f"lambda_dom={lambda_domain_epoch:.6f} "
                f"lambda_cdc={lambda_cdc_epoch:.6f} "
                f"loss={train_metrics['loss']:.6f} "
                f"tri={train_metrics['tri_loss']:.6f} "
                f"ce={train_metrics['ce_loss']:.6f} "
                f"dom={train_metrics['domain_loss']:.6f} "
                f"cdc={train_metrics['cdc_loss']:.6f} "
                f"triplet_acc={train_metrics['triplet_acc']:.2f}% "
                f"domain_acc={train_metrics['domain_acc']:.2f}% "
                f"val_loss={val_loss:.6f} "
                f"val_acc={val_acc:.2f}% "
                f"best_val_acc={best_val_acc:.2f}% "
                f"best_epoch={best_epoch} "
                f"time={elapsed:.1f}s"
            )

            print(msg)

            log_f.write(
                f"{epoch},{lambda_domain_epoch:.8f},{lambda_cdc_epoch:.8f},"
                f"{train_metrics['loss']:.8f},"
                f"{train_metrics['tri_loss']:.8f},"
                f"{train_metrics['ce_loss']:.8f},"
                f"{train_metrics['domain_loss']:.8f},"
                f"{train_metrics['cdc_loss']:.8f},"
                f"{train_metrics['triplet_acc']:.4f},"
                f"{train_metrics['domain_acc']:.4f},"
                f"{val_loss:.8f},{val_acc:.4f},{best_val_acc:.4f}\n"
            )
            log_f.flush()

            if args.early_stop > 0 and patience_counter >= args.early_stop:
                print(
                    f"Early stopped. Best epoch={best_epoch}, "
                    f"best val acc={best_val_acc:.2f}%"
                )
                break

    vectors_dir = MODEL_DIR / "vectors"
    if vectors_dir.exists():
        shutil.rmtree(vectors_dir)
    vectors_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 100)
    print("WDA+CDC training finished")
    print("Best epoch:", best_epoch)
    print("Best val acc:", best_val_acc)
    print("Best checkpoint:", seed_dir / "model_params.pth")
    print("Log:", log_path)
    print("=" * 100)


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--protocol", type=str, required=True)
    parser.add_argument("--exp", type=str, required=True)

    parser.add_argument("--run_name", type=str, default=None)
    parser.add_argument("--seed", type=str, default=None)

    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--gen", type=int, default=None)
    parser.add_argument("--forge", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--margin", type=float, default=None)
    parser.add_argument("--epochs", type=int, default=None)

    # WDA
    parser.add_argument("--lambda_domain", type=float, default=0.001)
    parser.add_argument("--grl_lambda", type=float, default=1.0)
    parser.add_argument("--domain_hidden_dim", type=int, default=128)
    parser.add_argument("--domain_dropout", type=float, default=0.2)
    parser.add_argument("--da_warmup_epochs", type=int, default=10)
    parser.add_argument(
        "--da_schedule",
        type=str,
        default="linear",
        choices=["constant", "linear"],
    )

    # CDC
    parser.add_argument("--lambda_cdc", type=float, default=0.005)
    parser.add_argument("--cdc_temperature", type=float, default=0.1)
    parser.add_argument("--cdc_warmup_epochs", type=int, default=10)
    parser.add_argument(
        "--cdc_schedule",
        type=str,
        default="linear",
        choices=["constant", "linear"],
    )

    parser.add_argument("--save_every", type=int, default=1)
    parser.add_argument("--early_stop", type=int, default=20)
    parser.add_argument("--min_delta", type=float, default=0.01)

    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--detect_anomaly", action="store_true")

    return parser.parse_args()


if __name__ == "__main__":
    try:
        args = parse_args()
        run_training(args)
    except Exception:
        traceback.print_exc()
        raise
