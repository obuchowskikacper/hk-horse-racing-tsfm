import os
import sys
import threading
import webbrowser
from pathlib import Path

PORT = 8501


def base_dir() -> Path:
    return Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parents[2]))


def main():
    root = base_dir()
    os.chdir(root)
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    from streamlit.web import cli as stcli

    sys.argv = ["streamlit", "run", str(root / "src" / "app" / "ui.py"),
                "--server.headless=true", f"--server.port={PORT}",
                "--global.developmentMode=false", "--browser.gatherUsageStats=false",
                "--client.toolbarMode=minimal"]
    threading.Timer(4, lambda: webbrowser.open(f"http://localhost:{PORT}")).start()
    print(f"HK Race Predictor running on http://localhost:{PORT}  (close this window to stop)")
    sys.exit(stcli.main())


if __name__ == "__main__":
    main()
