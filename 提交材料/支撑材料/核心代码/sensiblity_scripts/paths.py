"""把 code/ 加入路径，供本文件夹脚本引用 1.py–4.py 与 utils。"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CODE_DIR = HERE.parent
ROOT = CODE_DIR.parent

if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
