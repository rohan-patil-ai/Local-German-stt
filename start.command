#!/bin/sh
# Double-click in Finder to launch the web UI at http://127.0.0.1:8000
cd "$(dirname "$0")" && exec uv run run.py
