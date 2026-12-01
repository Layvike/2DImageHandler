"""Create a one-click Windows shortcut for the app.

Run once:

    python -m imagehandler.make_shortcut

Then double-click "2D Animated Imagehandler" on the Desktop. Uses PowerShell's
WScript.Shell to write a normal ``.lnk``, which is the only reliable way to get
a real icon and no console flash.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

APP_NAME = "2D Animated Imagehandler"


def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _powershell(script: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["powershell", "-NoProfile", "-NonInteractive", "-Command", script],
        capture_output=True,
        text=True,
    )


def create_shortcut(destination: Path, *, root: Path | None = None) -> Path:
    """Write a ``.lnk`` at ``destination`` pointing at the app. Returns its path."""
    root = root or project_root()
    pythonw = root / ".venv" / "Scripts" / "pythonw.exe"
    if not pythonw.exists():
        raise FileNotFoundError(
            f"{pythonw} is missing. Create the environment first:\n"
            "  python -m venv .venv\n"
            "  .venv\\Scripts\\python.exe -m pip install -r requirements.txt"
        )
    icon = root / "assets" / "icon.ico"
    destination = destination.with_suffix(".lnk")
    destination.parent.mkdir(parents=True, exist_ok=True)

    icon_line = f"$s.IconLocation = '{icon}'" if icon.exists() else ""
    script = (
        "$w = New-Object -ComObject WScript.Shell; "
        f"$s = $w.CreateShortcut('{destination}'); "
        f"$s.TargetPath = '{pythonw}'; "
        "$s.Arguments = '-m imagehandler.app'; "
        f"$s.WorkingDirectory = '{root}'; "
        f"$s.Description = '{APP_NAME}'; "
        f"{icon_line}; "
        "$s.Save()"
    )
    result = _powershell(script)
    if result.returncode != 0 or not destination.exists():
        raise OSError(f"could not create the shortcut: {result.stderr.strip()}")
    return destination


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    places = {
        "desktop": Path.home() / "Desktop",
        "start": Path.home() / "AppData" / "Roaming" / "Microsoft" / "Windows"
        / "Start Menu" / "Programs",
    }
    where = argv[0] if argv else "desktop"
    if where not in places:
        print(f"error: unknown location {where!r}; use one of {', '.join(places)}", file=sys.stderr)
        return 2
    try:
        path = create_shortcut(places[where] / APP_NAME)
    except (FileNotFoundError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(f"created {path}")
    print("Double-click it to start the app.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
