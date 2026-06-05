# -*- coding:utf-8 -*-
import argparse
import os
import sys
import traceback
from pathlib import Path
from collections import defaultdict

import numpy as np
import torch
from torch.utils.data import DataLoader
import yaml


ORIGINAL_CWD = Path.cwd()
MODEL_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = MODEL_DIR.parent

sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(MODEL_DIR))

os.chdir(MODEL_DIR)

from config import load, set_config
from model_factory import build_model
from data.domain_eval_data import domain_eval_dataset, domain_eval_collate_fn

def run_eval(args):
    if args.max_random_per_user is not None and args.max_random_per_user < 0:
        args.max_random_per_user = None
    protocol_path = resolve_path(args.protocol)
    ckpt_path = resolve_path(args.checkpoint)

    protocol = load_yaml(protocol_path)
    exp = select_experiment(protocol, args.exp)

    domain_to_id = build_domain_to_id(exp)

    print("=" * 100)
    print("TPDF-Net protocol evaluation")
    print("=" * 100)
    print("Protocol file:", protocol_path)
    print("Protocol:", protocol["protocol_name"])
    print("Experiment:", exp["name"])
    print("Type:", exp["type"])
    print("Train domains:", exp["train_domains"])
    print("Eval domains:", exp["eval_domains"])
    print("Test domain:", exp["test_domain"])
    print("Checkpoint:", ckpt_path)
    print("Domain to id:", domain_to_id)
    print("=" * 100)

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    print("Device:", device)

    ckpt = load_checkpoint(ckpt_path, device)

    num_writer = ckpt.get("num_writer", load("num_writer"))
    set_config("num_writer", num_writer)

    model = build_model(12, num_writer)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.to(device)
    model.eval()

    test_file = str(resolve_path(exp["test_file"]))

    test_set = domain_eval_dataset(
        file=test_file,
        domain_to_id=domain_to_id,
        verbose=True,
    )

    loader = DataLoader(
        test_set,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=domain_eval_collate_fn,
    )

    data = extract_embeddings(model, loader, device)

    results = {}

    for n_ref in args.n_refs:
        result = evaluate_reference_query_split_forgery(
            embeddings=data["embeddings"],
            user_ids=data["user_ids"],
            labels=data["labels"],
            n_ref=n_ref,
            score_mode=args.score_mode,
            max_random_per_user=args.max_random_per_user,
        )
        results[n_ref] = result

    print("=" * 100)
    print("Evaluation result")
    print("=" * 100)
    print("Experiment:", exp["name"])
    print("Test domain:", exp["test_domain"])

    for n_ref, result in results.items():
        print("-" * 100)
        print(f"{n_ref}-template protocol")
        print("Number of users evaluated:", result["num_users"])

        if result["random_eer"] is None:
            print("Random forgery EER: unavailable")
        else:
            print("Random forgery EER: {:.4f}%".format(result["random_eer"] * 100))
            print("Random threshold:", result["random_threshold"])
            print("Random FAR/FRR:", result["random_stat"])
            print("Random scores:", result["num_random_scores"])

        if result["skilled_eer"] is None:
            print("Skilled forgery EER: unavailable")
        else:
            print("Skilled forgery EER: {:.4f}%".format(result["skilled_eer"] * 100))
            print("Skilled threshold:", result["skilled_threshold"])
            print("Skilled FAR/FRR:", result["skilled_stat"])
            print("Skilled scores:", result["num_skilled_scores"])  

    output_dir = MODEL_DIR / "eval_results"
    output_dir.mkdir(parents=True, exist_ok=True)

    ckpt_tag = ckpt_path.parent.name
    out_path = output_dir / f"{exp['name']}_{ckpt_tag}_eval.txt"
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(f"protocol: {protocol['protocol_name']}\n")
        f.write(f"experiment: {exp['name']}\n")
        f.write(f"type: {exp['type']}\n")
        f.write(f"test_domain: {exp['test_domain']}\n")
        f.write(f"checkpoint: {ckpt_path}\n")

        for n_ref, result in results.items():
            f.write(f"num_users_{n_ref}: {result['num_users']}\n")

            f.write(f"random_eer_{n_ref}: {result['random_eer']}\n")
            f.write(f"random_eer_percent_{n_ref}: "
                f"{None if result['random_eer'] is None else result['random_eer'] * 100}\n")
            f.write(f"random_threshold_{n_ref}: {result['random_threshold']}\n")
            f.write(f"random_stat_{n_ref}: {result['random_stat']}\n")
            f.write(f"num_random_scores_{n_ref}: {result['num_random_scores']}\n")

            f.write(f"skilled_eer_{n_ref}: {result['skilled_eer']}\n")
            f.write(f"skilled_eer_percent_{n_ref}: "
                    f"{None if result['skilled_eer'] is None else result['skilled_eer'] * 100}\n")
            f.write(f"skilled_threshold_{n_ref}: {result['skilled_threshold']}\n")
            f.write(f"skilled_stat_{n_ref}: {result['skilled_stat']}\n")
            f.write(f"num_skilled_scores_{n_ref}: {result['num_skilled_scores']}\n")

    print("Saved result to:", out_path)

if __name__ == "__main__":
    try:
        args = parse_args()
        run_eval(args)
    except Exception:
        traceback.print_exc()
        raise
