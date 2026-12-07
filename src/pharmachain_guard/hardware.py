import os

import numpy as np
import pandas as pd

from . import state


def collect_hardware():
    import platform
    import subprocess
    import sklearn
    import torch
    import xgboost

    def sh(cmd):
        try:
            return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=20).stdout.strip()
        except Exception:
            return ''
    info = {'cpu_model': sh("lscpu | grep 'Model name' | head -1 | cut -d: -f2").strip(), 'cpu_count': os.cpu_count(), 'ram_total': sh("free -h | awk '/Mem:/ {print $2}'"), 'platform': platform.platform(), 'python': platform.python_version(), 'torch': torch.__version__, 'xgboost': xgboost.__version__, 'sklearn': sklearn.__version__, 'numpy': np.__version__, 'pandas': pd.__version__}
    state.HW = info
    state.R['hardware'] = info
    return info
