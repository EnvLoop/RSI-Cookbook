"""Stable, sanitized inference extension diagnostics."""


class ExtensionError(ValueError):
    def __init__(self, code: str) -> None:
        super().__init__(code.lower().replace('_', ' '))
        self.code = code
