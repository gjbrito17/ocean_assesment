"""CLI router — Rich-powered terminal chat interface."""

import logging

from rich.console import Console
from rich.panel import Panel
from rich.prompt import Prompt

from application.services.conversation_service import ConversationService
from domain.entities.conversation import ConversationState

logger = logging.getLogger(__name__)

console = Console()

WELCOME_MESSAGE = (
    "[bold cyan]OCEAN[/bold cyan] — Big Five Personality Assessment Chat\n\n"
    "Type your messages below. The assistant will respond in real time.\n"
    "Type [bold]quit[/bold] or [bold]exit[/bold] to end the session."
)

GOODBYE_MESSAGE = "Thanks for chatting! Goodbye."


async def main(verbose: int = 0) -> None:
    """Run the interactive chat loop."""
    # Lazy imports to keep wiring inside the entry point
    from infrastructure.config.settings import get_settings
    from infrastructure.repositories.lmstudio_repository import LmStudioRepository

    settings = get_settings()
    llm = LmStudioRepository(settings)
    service = ConversationService(llm)
    state = ConversationState()

    console.print()
    console.print(Panel(WELCOME_MESSAGE, border_style="cyan", expand=False))
    console.print()

    logger.info("Chat session started")

    try:
        while True:
            try:
                user_input = Prompt.ask("[bold green]You[/bold green]")
            except (EOFError, KeyboardInterrupt):
                console.print()
                break

            if user_input.strip().lower() in ("quit", "exit", ""):
                break

            # Stream the assistant's response
            console.print("[bold blue]Assistant[/bold blue]: ", end="")

            async for chunk in service.send_message(state, user_input):
                if isinstance(chunk, ConversationState):
                    state = chunk
                else:
                    console.file.write(chunk)
                    console.file.flush()

            console.file.write("\n")  # newline after response
            console.print()  # blank line between turns

    except KeyboardInterrupt:
        pass

    console.print()
    console.print(
        Panel(GOODBYE_MESSAGE, border_style="cyan", expand=False),
    )

    logger.info(
        "Chat session ended (%d messages)",
        len(state.messages),
    )
