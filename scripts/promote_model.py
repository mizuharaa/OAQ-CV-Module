"""Promote a trained OAQ model and preserve the previous custom checkpoint."""

from __future__ import annotations

import argparse
import json

from oaq_state_detection.deployment import promote_checkpoint


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--models-dir", default="models")
    args = parser.parse_args()
    result = promote_checkpoint(args.candidate, args.models_dir)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
