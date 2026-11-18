"""批量作图一律用非交互后端，避免调试器里弹出窗口或卡住。"""
from __future__ import annotations

import os

os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib

matplotlib.use("Agg", force=True)

import matplotlib.pyplot as plt

plt.ioff()
