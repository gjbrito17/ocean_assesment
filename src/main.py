"""Entry point for the OCEAN personality assessment chat."""

import argparse
import asyncio
import logging
import sys


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description="OCEAN — Big Five Personality Assessment Chat",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="count",
        default=0,
        help="Increase log verbosity (-v for INFO, -vv for DEBUG)",
    )
    return parser.parse_args()


def configure_logging(verbosity: int) -> None:
    """Set up logging based on verbosity level."""
    level = {0: logging.WARNING, 1: logging.INFO}.get(verbosity, logging.DEBUG)

    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(name)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
        stream=sys.stderr,
    )

    # Silence noisy third-party loggers unless at full DEBUG
    if verbosity < 2:
        for name in ("httpx", "httpcore", "litellm", "dspy", "LiteLLM"):
            logging.getLogger(name).setLevel(logging.WARNING)


if __name__ == "__main__":
    args = parse_args()
    configure_logging(args.verbose)

    from routers.cli import main

    asyncio.run(main(verbose=args.verbose))
