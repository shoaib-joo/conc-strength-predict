"""Command line entry point: ``concrete-strength {prepare,train,predict,info}``."""

import argparse
import json
import sys

import pandas as pd

from concrete_strength.registry import DATASETS, load_bundle


def _selected(choice):
    return DATASETS if choice == "all" else (choice,)


def cmd_prepare(args):
    from concrete_strength.pipelines.prepare import PREPARE
    for dataset in _selected(args.dataset):
        PREPARE[dataset]()


def cmd_train(args):
    from concrete_strength.pipelines.train import TRAIN
    for dataset in _selected(args.dataset):
        TRAIN[dataset]()


def cmd_predict(args):
    bundle = load_bundle(args.dataset)
    inputs = pd.read_csv(args.input)
    # Ignore the target / grouping columns so a processed dataset can be scored as-is.
    inputs = inputs.drop(columns=[bundle.card["target"], "paper_reference"], errors="ignore")
    result = pd.concat([inputs, bundle.predict(inputs)], axis=1)
    if args.output:
        result.to_csv(args.output, index=False)
        print(f"Wrote {len(result)} predictions to {args.output}")
    else:
        result.to_csv(sys.stdout, index=False, lineterminator="\n")


def cmd_info(args):
    card = load_bundle(args.dataset).card
    card = {k: v for k, v in card.items() if k != "features"}
    print(json.dumps(card, indent=2))


def main(argv=None):
    parser = argparse.ArgumentParser(prog="concrete-strength", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("prepare", help="raw csv -> processed datasets")
    p.add_argument("dataset", choices=[*DATASETS, "all"], nargs="?", default="all")
    p.set_defaults(func=cmd_prepare)

    p = sub.add_parser("train", help="train, select and save a model")
    p.add_argument("dataset", choices=[*DATASETS, "all"], nargs="?", default="all")
    p.set_defaults(func=cmd_train)

    p = sub.add_parser("predict", help="score a csv of mixes with a trained model")
    p.add_argument("dataset", choices=DATASETS)
    p.add_argument("--input", required=True, help="csv with one mix per row")
    p.add_argument("--output", help="where to write predictions (default: stdout)")
    p.set_defaults(func=cmd_predict)

    p = sub.add_parser("info", help="show the model card of a trained model")
    p.add_argument("dataset", choices=DATASETS)
    p.set_defaults(func=cmd_info)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
