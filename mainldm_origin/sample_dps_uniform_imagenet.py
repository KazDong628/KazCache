#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""ImageNet-256 条件生成：多 N 采样 + 自动 batch_eval。参见 ``sample_dps_uniform_common.py``。"""
import os
import sys

_ORIG = os.path.dirname(os.path.abspath(__file__))
if _ORIG not in sys.path:
    sys.path.insert(0, _ORIG)

from sample_dps_uniform_common import run_sample_eval

if __name__ == "__main__":
    run_sample_eval("imagenet")
