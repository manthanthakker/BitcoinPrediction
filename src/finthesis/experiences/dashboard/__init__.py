"""Read-only local diagnostics over the shared Finthesis research artifacts."""

from .reader import DashboardReader
from .render import render_html

__all__=["DashboardReader","render_html"]
