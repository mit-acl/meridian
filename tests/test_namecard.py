"""The namecard prints before a pipeline's heavy imports, so it must stay standard library only."""

import io
import subprocess
import sys

from meridian.namecard import _NAMECARD, namecard


def test_namecard_imports_only_the_standard_library():
    # a fresh interpreter, so modules already imported by the tests don't count
    code = (
        "import sys; before = set(sys.modules); import meridian.namecard; "
        "print('\\n'.join(sorted({m.split('.')[0] for m in set(sys.modules) - before})))"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    ).stdout
    imported = set(out.split())
    assert imported - set(sys.stdlib_module_names) == {"meridian"}


def test_namecard_is_plain_text_unless_a_terminal():
    redirected = io.StringIO()  # e.g. a log file: no escape codes
    namecard(file=redirected)
    assert redirected.getvalue() == "\n".join(_NAMECARD) + "\n\n"

    colored = io.StringIO()
    namecard(file=colored, color=True)
    assert "\033[" in colored.getvalue()
