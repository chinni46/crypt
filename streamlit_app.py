"""Streamlit Cloud entrypoint for the crypto analysis dashboard.

Streamlit Cloud expects a top-level script. This file simply delegates
to the main app defined in src/dashboard/app.py.
"""

from src.dashboard.app import main


if __name__ == "__main__":
    main()
