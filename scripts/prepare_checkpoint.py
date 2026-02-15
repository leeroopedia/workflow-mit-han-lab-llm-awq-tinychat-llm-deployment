#!/usr/bin/env python3
"""
Prepare AWQ-quantized checkpoints for TinyChat deployment.

Utilities for splitting large checkpoints into per-layer shards
(for memory-efficient loading on edge devices) and checking
checkpoint format compatibility.

Usage:
    # Split a checkpoint into per-layer shards:
    python scripts/prepare_checkpoint.py split \
        --input /path/to/model-awq-w4-g128-v2.pt \
        --output /path/to/shards/

    # Check checkpoint version:
    python scripts/prepare_checkpoint.py check \
        --input /path/to/model-awq-w4-g128.pt

    # Show all options:
    python scripts/prepare_checkpoint.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

# Add project root to path
project_root = str(Path(__file__).resolve().parent.parent)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from src.utils.checkpoint import (
    split_checkpoint,
    check_checkpoint_version,
    get_default_output_folder,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def cmd_split(args: argparse.Namespace) -> None:
    """Split a checkpoint into per-layer shards."""
    output = args.output or get_default_output_folder(args.input)
    logger.info("Splitting %s -> %s", args.input, output)
    count = split_checkpoint(args.input, output)
    logger.info("Created %d shard files.", count)


def cmd_check(args: argparse.Namespace) -> None:
    """Check checkpoint format version."""
    is_v2 = check_checkpoint_version(args.input)
    if is_v2:
        print(f"OK: {args.input} is in v2 format.")
    else:
        print(f"WARNING: {args.input} may not be in v2 format.")
        print("Consider converting with tinychat/offline-weight-repacker.py")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # Split command
    split_parser = subparsers.add_parser(
        "split", help="Split checkpoint into per-layer shards"
    )
    split_parser.add_argument(
        "--input", type=str, required=True,
        help="Path to the checkpoint file (.pt)",
    )
    split_parser.add_argument(
        "--output", type=str, default=None,
        help="Output directory for shards (default: input path without .pt)",
    )

    # Check command
    check_parser = subparsers.add_parser(
        "check", help="Check checkpoint format version"
    )
    check_parser.add_argument(
        "--input", type=str, required=True,
        help="Path to the checkpoint file (.pt)",
    )

    args = parser.parse_args()
    if args.command is None:
        parser.print_help()
        sys.exit(1)

    if args.command == "split":
        cmd_split(args)
    elif args.command == "check":
        cmd_check(args)


if __name__ == "__main__":
    main()
