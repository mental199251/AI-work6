#!/usr/bin/env bash
set -euo pipefail

# AutoDL/Ubuntu 服务器推荐在 conda base 或你自己的 conda 环境中执行。
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

python - <<'PY'
import sys
print('Python:', sys.version)
try:
    import torch
    print('Torch:', torch.__version__)
    print('CUDA available:', torch.cuda.is_available())
    if torch.cuda.is_available():
        print('GPU:', torch.cuda.get_device_name(0))
except Exception as e:
    print('Torch check failed:', e)
PY
