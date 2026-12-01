"""Fixtures shared by the test modules."""

from __future__ import annotations

import tkinter as tk

import pytest


@pytest.fixture(scope="session")
def tk_session():
    # One interpreter per session: creating and destroying many tk.Tk() in a
    # process is flaky (Tcl sometimes fails to find its init scripts again).
    try:
        root = tk.Tk()
    except tk.TclError as e:
        pytest.skip(f"Tk unavailable: {e}")
    root.withdraw()
    yield root
    root.destroy()


@pytest.fixture
def tk_root(tk_session):
    """A fresh hidden window per test."""
    win = tk.Toplevel(tk_session)
    win.withdraw()
    yield win
    win.destroy()
    tk_session.update()
