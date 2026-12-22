"""Autonomous, tenant-scoped model evaluations, separate from legacy training jobs."""

import os

BRAND = os.getenv("MODELVERITY_BRAND", "Axis").strip()[:48] or "Axis"
VERSION = "mv-1.0"
