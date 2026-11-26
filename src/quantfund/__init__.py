"""quantfund — a spec-driven quantitative hedge fund system.

See ``docs/`` for the first-principles design and per-module specs (SPEC-01 … SPEC-07).
"""

__version__ = "0.1.0"


def main() -> None:  # console-script entry point
    from quantfund.cli import app

    app()
