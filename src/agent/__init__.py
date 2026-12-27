"""Agentic layer over the deterministic analyzer.

`tools` exposes the analysis as read-only functions; `gates` holds the
deterministic checks every tool call and every final answer must pass.
The model never computes a number — it can only cite numbers a tool returned.
"""
