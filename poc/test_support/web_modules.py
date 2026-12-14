"""Patch helpers for names the web modules import from elsewhere.

Before the split, every web route lived in web_app.py, so patching one
imported name (for example WEB_OUTPUT_DIR) on web_app reached all of them.
The routes now live in several modules of the `web` package, each with its
own binding of such names. These helpers patch or set the name in every
module that binds it, and fail loudly if no module does.
"""
from __future__ import annotations

from contextlib import ExitStack, contextmanager
from typing import Any, Iterator
from unittest.mock import DEFAULT, patch

import web_app
from web import (
    accounts,
    agent_sessions,
    capability,
    common,
    devices,
    app_features,
    motion,
    preview,
    shared,
)

WEB_MODULES = (web_app, shared, common, accounts, devices, app_features, motion,
               agent_sessions, capability, preview)


def _holders(name: str) -> list[Any]:
    holders = [module for module in WEB_MODULES if name in vars(module)]
    if not holders:
        raise AttributeError(f"no web module binds {name!r}")
    return holders


@contextmanager
def patch_web(name: str, new: Any = DEFAULT, **kwargs: Any) -> Iterator[Any]:
    """patch.object(<every web module binding name>, name, ...), one shared replacement.

    Takes the same arguments as patch.object; the replacement (given or created
    from kwargs such as side_effect) is installed in every binding module and
    returned, so assertions on it see calls from all of them.
    """
    first, *rest = _holders(name)
    with ExitStack() as stack:
        replacement = stack.enter_context(patch.object(first, name, new, **kwargs))
        for module in rest:
            stack.enter_context(patch.object(module, name, replacement))
        yield replacement


def set_web(name: str, value: Any) -> None:
    """Rebind name in every web module that binds it (not undone automatically)."""
    for module in _holders(name):
        setattr(module, name, value)
