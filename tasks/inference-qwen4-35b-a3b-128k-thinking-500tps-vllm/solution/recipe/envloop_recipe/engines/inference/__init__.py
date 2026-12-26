"""vLLM serving entrypoints and command construction."""

from .cli_args import engine_command

__all__ = ["engine_command", "main"]


def main() -> int:
    from .serve import main as execute

    return execute()
