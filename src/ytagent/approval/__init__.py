"""Approval queue dashboard: the human gate before anything goes public."""

from ytagent.approval.web import check_bind_allowed, create_app, serve

__all__ = ["check_bind_allowed", "create_app", "serve"]
