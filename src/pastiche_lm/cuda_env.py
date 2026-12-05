"""GPU のメモリ確保の設定（学習・生成・評価で共通）。

PyTorch のメモリ確保の設定は、torch を import する前に環境変数で決める必要がある。
各コマンドのモジュールの先頭（torch を import する前）で setup() を呼ぶ。

expandable_segments：確保したメモリの塊を伸ばして使い回し、断片化（空いているのに使えない隙間）を
減らす。語彙が約20万あるため出力の計算で大きな一時領域が確保と解放を繰り返し、この設定がないと
予約メモリが割り当ての1.5倍以上に膨らんで、GPU の物理メモリ 12GB を超えた（docs/ENVIRONMENT.md）。
外から同じ環境変数を指定した場合は、そちらを優先する。
"""

from __future__ import annotations

import os

from pastiche_lm.config import load_config


def setup() -> None:
    conf = load_config("train_qlora")["training"].get("cuda_alloc_conf")
    if conf:
        os.environ.setdefault("PYTORCH_ALLOC_CONF", conf)
