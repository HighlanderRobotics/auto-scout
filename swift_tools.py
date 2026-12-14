"""Apple Vision helpers written in Swift, as compiled programs in bin/.

The release ships them already compiled, so a Mac without Xcode can use them. In a developer checkout
they are compiled once with swiftc and rebuilt when the .swift source is newer.
"""
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def swift_tool(name):
    exe, src = ROOT / "bin" / name, ROOT / f"{name}.swift"
    if sys.platform != "darwin":
        raise SystemExit("Reading text with Apple Vision needs macOS for now.")
    fresh = exe.exists() and (not src.exists() or exe.stat().st_mtime >= src.stat().st_mtime)
    if fresh or (exe.exists() and not shutil.which("swiftc")):
        return exe
    if not shutil.which("swiftc"):
        raise SystemExit(f"Missing bin/{name}. Install Xcode command line tools (xcode-select --install) or use the release.")
    exe.parent.mkdir(exist_ok=True)
    subprocess.run(["swiftc", "-O", "-o", str(exe), str(src)], check=True)
    return exe
