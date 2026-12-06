"""Resonant assistant core: one system prompt, RG memory, and tools the model calls itself.

Shared by text chat (loop.py) and live voice (voice.py). Replaces the old pipeline (tool classifier,
persona agents, team/debate/spawn, forced fallback, separate architect), which lost a blind A/B to
exactly this design (docs/CHAT_AB_2026-12-06.md).
"""
