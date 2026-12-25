"""Evaluate a base model or trained adapter on a music similarity benchmark."""

import argparse


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=["mgphot", "mtt", "jamendo"])
    parser.add_argument(
        "checkpoint", help="base or a checkpoint stem such as step-2500"
    )
    parser.add_argument(
        "--with-retrieval", action="store_true", help="Include MGPHot retrieval"
    )
    args = parser.parse_args()
    if args.dataset == "mgphot":
        from cmr import qwen_test

        qwen_test.main(args.checkpoint, args.with_retrieval)
    else:
        if args.with_retrieval:
            parser.error("--with-retrieval requires the mgphot dataset")
        from cmr import qwen_ood

        qwen_ood.main(args.dataset, args.checkpoint)


if __name__ == "__main__":
    main()
