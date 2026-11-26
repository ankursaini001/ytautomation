"""Template registry. Every module in this package that defines ``TEMPLATE`` (an instance) or ``TEMPLATES``
(a list of instances) is discovered automatically, so adding a format never edits a shared file.
"""

from __future__ import annotations

import importlib
import logging
import pkgutil
from functools import lru_cache

from ytagent.production.base import Template, TemplateError

log = logging.getLogger(__name__)


@lru_cache
def _discover() -> dict[str, Template]:
    found: dict[str, Template] = {}
    for mod in sorted(pkgutil.iter_modules(__path__), key=lambda m: m.name):
        if mod.name.startswith("_"):
            continue
        module = importlib.import_module(f"{__name__}.{mod.name}")
        items = list(getattr(module, "TEMPLATES", []))
        if getattr(module, "TEMPLATE", None) is not None:
            items.append(module.TEMPLATE)
        for t in items:
            if not isinstance(t, Template):
                raise TemplateError(f"{module.__name__}: {t!r} does not satisfy the Template protocol")
            if t.key in found:
                raise TemplateError(f"duplicate template key {t.key!r} ({module.__name__})")
            found[t.key] = t
    return found


def all_templates() -> dict[str, Template]:
    return dict(_discover())


def get_template(key: str) -> Template:
    try:
        return _discover()[key]
    except KeyError:
        raise TemplateError(f"unknown template {key!r}; known: {sorted(_discover())}") from None


def kid_safe_templates() -> dict[str, Template]:
    return {k: t for k, t in _discover().items() if t.kid_safe}
