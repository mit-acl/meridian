"""The MERIDIAN banner that pipeline entry points print first.

Standard library only, so the banner prints right away instead of after heavy
imports such as open3d and torch.
"""

import os
import sys

_NAMECARD = (
    "███╗   ███╗███████╗██████╗ ██╗██████╗ ██╗ █████╗ ███╗   ██╗",
    "████╗ ████║██╔════╝██╔══██╗██║██╔══██╗██║██╔══██╗████╗  ██║",
    "██╔████╔██║█████╗  ██████╔╝██║██║  ██║██║███████║██╔██╗ ██║",
    "██║╚██╔╝██║██╔══╝  ██╔══██╗██║██║  ██║██║██╔══██║██║╚██╗██║",
    "██║ ╚═╝ ██║███████╗██║  ██║██║██████╔╝██║██║  ██║██║ ╚████║",
    "╚═╝     ╚═╝╚══════╝╚═╝  ╚═╝╚═╝╚═════╝ ╚═╝╚═╝  ╚═╝╚═╝  ╚═══╝",
)
_NAMECARD_STYLE = "\033[1;92;44m"  # bold bright-green text on a blue background
_ANSI_RESET = "\033[0m"


def namecard(file=None, color=None):
    """Print the MERIDIAN block-letter banner (green on a blue card).

    Args:
        file: stream to write to (default sys.stdout).
        color: force colour on/off. By default colour is used only when `file`
            is a terminal and NO_COLOR is unset, so redirected logs get the plain
            letters instead of escape codes.
    """
    file = sys.stdout if file is None else file
    if color is None:
        color = (
            getattr(file, "isatty", lambda: False)() and "NO_COLOR" not in os.environ
        )
    if color:
        pad = " " * 3
        blank = " " * len(_NAMECARD[0])
        rows = [blank, *_NAMECARD, blank]
        text = "\n".join(f"{_NAMECARD_STYLE}{pad}{r}{pad}{_ANSI_RESET}" for r in rows)
    else:
        text = "\n".join(_NAMECARD)
    try:
        print(text + "\n", file=file, flush=True)
    except UnicodeEncodeError:  # non-UTF-8 stream: a banner must never stop a run
        pass
