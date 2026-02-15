"""CLI presentation — Rich-powered terminal chat interface."""

import argparse
import asyncio
import logging
import sys

from rich.console import Console
from rich.panel import Panel
from rich.prompt import Prompt
from rich.status import Status
from rich.table import Table

from application.services.assessment_service import AssessmentService
from application.services.conversation_service import ConversationService
from presentation.schemas import PersonalityProfileSchema

logger = logging.getLogger(__name__)

console = Console()

WELCOME_MESSAGE = (
    "[bold cyan]OCEAN[/bold cyan] — Big Five Personality Assessment\n\n"
    "I'll ask you a few questions to learn about your personality.\n"
    "Answer naturally — there are no right or wrong answers.\n"
    "Type [bold]quit[/bold] or [bold]exit[/bold] to end early."
)

GOODBYE_MESSAGE = "Thanks for chatting! Goodbye."

GREETING = (
    "Hi! I'm going to ask you a few questions to get to know your "
    "personality. There are no right or wrong answers — just share "
    "whatever comes naturally.\n\n"
    "Let's start: What do you enjoy doing in your free time, and "
    "how do you usually decide what to do?"
)


def _display_profile(profile: PersonalityProfileSchema) -> None:
    """Render the personality profile as a Rich table + insight panel."""
    table = Table(
        title="Big Five Personality Profile",
        title_style="bold cyan",
        show_lines=True,
        expand=False,
    )
    table.add_column("Dimension", style="bold")
    table.add_column("Score", justify="center", width=7)
    table.add_column("Reasoning")

    for ds in profile.scores:
        label = ds.dimension.capitalize()
        score_display = f"{ds.score:.0f}/5"
        table.add_row(label, score_display, ds.reasoning)

    console.print()
    console.print(table)
    console.print()
    console.print(
        Panel(
            profile.insight,
            title="[bold cyan]Insight[/bold cyan]",
            border_style="cyan",
            expand=False,
        ),
    )


async def main(verbose: int = 0) -> None:
    """Run the interactive interview and assessment."""
    # Lazy imports to keep wiring inside the entry point
    from infrastructure.config.settings import get_settings
    from infrastructure.repositories.lmstudio_repository import (
        LmStudioRepository,
    )

    settings = get_settings()
    llm = LmStudioRepository(settings)
    conversation_svc = ConversationService(llm)
    assessment_svc = AssessmentService(llm)

    console.print()
    console.print(
        Panel(WELCOME_MESSAGE, border_style="cyan", expand=False),
    )
    console.print()

    logger.info("Chat session started")

    # ---- Phase 1: Adaptive interview ----

    # Assistant speaks first with a fixed greeting
    console.print("[bold blue]Assistant[/bold blue]: ", end="")
    console.print(GREETING)
    console.print()
    conversation_svc.record_greeting(GREETING)

    try:
        while not conversation_svc.assessment_ready:
            try:
                user_input = Prompt.ask(
                    "[bold green]You[/bold green]",
                )
            except (EOFError, KeyboardInterrupt):
                console.print()
                break

            if user_input.strip().lower() in ("quit", "exit", ""):
                break

            console.print(
                "[bold blue]Assistant[/bold blue]: ",
                end="",
            )

            async for token in conversation_svc.send_message(
                user_input,
            ):
                console.file.write(token)
                console.file.flush()

            console.file.write("\n")
            console.print()

    except KeyboardInterrupt:
        pass

    # ---- Phase 2: Personality assessment ----
    if conversation_svc.assessment_ready:
        console.print()
        with Status(
            "[bold cyan]Analyzing your personality...[/bold cyan]",
            console=console,
            spinner="dots",
        ):
            try:
                result = await assessment_svc.assess(
                    conversation_svc.state,
                )
                profile = PersonalityProfileSchema.model_validate(
                    result,
                    from_attributes=True,
                )
            except RuntimeError:
                console.print(
                    "[bold red]Assessment failed. Please try again.[/bold red]",
                )
                return

        _display_profile(profile)

    console.print()
    console.print(
        Panel(GOODBYE_MESSAGE, border_style="cyan", expand=False),
    )

    logger.info(
        "Chat session ended (%d turns, assessed=%s)",
        conversation_svc.turn_count,
        conversation_svc.assessment_ready,
    )


# ------------------------------------------------------------------
# CLI entry point (called by `uv run ocean`)
# ------------------------------------------------------------------


def _parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description="OCEAN — Big Five Personality Assessment Chat",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="count",
        default=0,
        help="Increase log verbosity (-v INFO, -vv DEBUG)",
    )
    return parser.parse_args()


def _configure_logging(verbosity: int) -> None:
    """Set up logging based on verbosity level."""
    level = {0: logging.WARNING, 1: logging.INFO}.get(
        verbosity,
        logging.DEBUG,
    )

    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(name)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
        stream=sys.stderr,
    )

    if verbosity < 2:
        for name in (
            "httpx",
            "httpcore",
            "litellm",
            "dspy",
            "LiteLLM",
        ):
            logging.getLogger(name).setLevel(logging.WARNING)


def cli_entry() -> None:
    """Synchronous entry point for ``[project.scripts]``."""
    args = _parse_args()
    _configure_logging(args.verbose)
    asyncio.run(main(verbose=args.verbose))
