"""Local, privacy-bounded business intelligence dashboards and reports.

The package is deliberately independent from the chat/agent graph.  Nothing in
it calls a model or an external service: declarative specs are validated,
executed locally against the local dataset, aggregated, cached and rendered to
a static A4 report document.
"""

from .registry import SEMANTICS_VERSION

__all__ = ["SEMANTICS_VERSION"]
