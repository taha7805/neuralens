"""
run.py — unified entry point.

Usage:
    python run.py          → starts both API (background) + Streamlit UI
    python run.py api      → FastAPI only  → http://localhost:8000/docs
    python run.py ui       → Streamlit only → http://localhost:8501
"""
import sys
import subprocess
import threading
import time


def run_api():
    try:
        subprocess.run(
            ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000", "--reload"],
            check=True,
        )
    except subprocess.CalledProcessError as e:
        print(f"[run.py] API process exited with error: {e}", file=sys.stderr)
        sys.exit(1)
    except FileNotFoundError:
        print("[run.py] 'uvicorn' not found. Run: pip install uvicorn", file=sys.stderr)
        sys.exit(1)


def run_ui():
    try:
        subprocess.run(
            [
                "streamlit", "run", "app/streamlit_app.py",
                "--server.port", "8501",
                "--server.address", "0.0.0.0",
            ],
            check=True,
        )
    except subprocess.CalledProcessError as e:
        print(f"[run.py] UI process exited with error: {e}", file=sys.stderr)
        sys.exit(1)
    except FileNotFoundError:
        print("[run.py] 'streamlit' not found. Run: pip install streamlit", file=sys.stderr)
        sys.exit(1)


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "both"

    if mode == "api":
        print("[run.py] Starting FastAPI → http://localhost:8000/docs")
        run_api()
    elif mode == "ui":
        print("[run.py] Starting Streamlit → http://localhost:8501")
        run_ui()
    else:
        print("[run.py] Starting API (background) + Streamlit UI …")
        api_thread = threading.Thread(target=run_api, daemon=True, name="api-thread")
        api_thread.start()
        time.sleep(1.5)   # let API bind its port before UI starts
        run_ui()


if __name__ == "__main__":
    main()
