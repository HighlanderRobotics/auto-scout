"""Start the Auto Scout desktop app.

  .venv/bin/python app/main.py            # native window (pywebview), falls back to the browser
  .venv/bin/python app/main.py --browser  # always open in the default browser
  .venv/bin/python app/main.py --port 8780 --no-window   # server only

pywebview uses WebKit on macOS, Edge WebView2 on Windows and GTK/Qt WebKit on Linux, so the same
UI runs on all three. Everything stays on this computer (127.0.0.1).
"""
import argparse
import sys
import time
import webbrowser
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from backend import QUEUE, serve  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--port", type=int, default=0)
    p.add_argument("--browser", action="store_true", help="open in the default browser instead of a window")
    p.add_argument("--no-window", action="store_true", help="only run the server")
    a = p.parse_args()
    server, url = serve(a.port)
    print(f"Auto Scout running at {url}", flush=True)
    if a.no_window:
        return wait_forever()
    if not a.browser:
        try:
            import webview
        except ImportError:
            print("pywebview not installed (pip install -r requirements-app.txt); opening the browser.", flush=True)
        else:
            api = Api()
            window = webview.create_window("Auto Scout", url, width=1360, height=900, min_size=(980, 640),
                                           background_color="#0b1220", js_api=api)
            api.window = window
            mac_dock_icon()
            def stop_jobs():  # pywebview needs a None/hashable return value
                for job in QUEUE.jobs.values():
                    if job.status == "running":
                        job.cancel()
            window.events.closing += stop_jobs
            webview.start()
            server.shutdown()
            return
    webbrowser.open(url)
    wait_forever()


class Api:
    """Functions the page can call as window.pywebview.api.* (native dialogs)."""

    def __init__(self):
        self.window = None

    def choose_video(self):
        import webview
        kind = getattr(webview, "FileDialog", None)
        dialog = kind.OPEN if kind else webview.OPEN_DIALOG
        picked = self.window.create_file_dialog(dialog, file_types=("Video files (*.mp4;*.mov;*.mkv;*.webm)", "All files (*.*)"))
        return picked[0] if picked else None


def mac_dock_icon():
    """Show the Auto Scout icon and name in the Dock instead of Python's (macOS only, best effort)."""
    import platform
    if platform.system() != "Darwin":
        return
    try:
        from AppKit import NSApplication, NSImage
        from Foundation import NSBundle
        icon = Path(__file__).resolve().parent / "assets" / "icon.png"
        info = NSBundle.mainBundle().infoDictionary()
        if info is not None:
            info["CFBundleName"] = "Auto Scout"
        if icon.is_file():
            NSApplication.sharedApplication().setApplicationIconImage_(NSImage.alloc().initWithContentsOfFile_(str(icon)))
    except Exception:
        pass


def wait_forever():
    try:
        while True:
            time.sleep(3600)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
