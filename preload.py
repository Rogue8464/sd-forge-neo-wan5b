"""Forge Neo extension CLI argument registration for sd-forge-neo-wan5b.

Allows selecting the UI and terminal output language from `webui-user.bat`:
    set COMMANDLINE_ARGS=--wan5b-lang zh
    set COMMANDLINE_ARGS=--wan5b-lang en
"""

from __future__ import annotations


def preload(parser) -> None:
    parser.add_argument(
        "--wan5b-lang",
        type=str,
        default="en",
        help="Language for sd-forge-neo-wan5b UI and terminal output (en / zh / zh-TW). Default: en",
    )
