"""設定ファイル（configs/*.yaml）の読み込み。

設定値をコードに直接書かず YAML に集めるのは、モデルやハイパーパラメータを
差し替えて試すときに、コードを触らずに済ませるため（SPEC 10章）。

configs/local.yaml は作品名やデータのパスなど、公開しない情報だけを書くファイルで、
.gitignore で Git から外している（SPEC 1.4章）。ひな形は configs/local.example.yaml。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

# このファイルは src/pastiche_lm/config.py にあるので、3つ上がプロジェクトのルート。
# カレントディレクトリに頼らず、どこから実行しても同じ場所を指すようにする。
PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = PROJECT_ROOT / "configs"


def load_yaml(path: str | Path) -> dict[str, Any]:
    """YAML を辞書として読む。相対パスはプロジェクトのルートを基準にする。"""
    path = resolve_path(path)
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return data or {}


def load_config(name: str) -> dict[str, Any]:
    """configs/<name>.yaml を読む（例：load_config("train_qlora")）。"""
    return load_yaml(CONFIG_DIR / f"{name}.yaml")


def load_local() -> dict[str, Any]:
    """configs/local.yaml を読む。ない場合は、作り方をエラーで伝える。"""
    path = CONFIG_DIR / "local.yaml"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} がありません。configs/local.example.yaml をコピーして作ってください"
            "（このファイルは Git に入りません）。"
        )
    return load_yaml(path)


def resolve_path(path: str | Path) -> Path:
    """相対パスをプロジェクトのルート基準の絶対パスにする。"""
    path = Path(path)
    return path if path.is_absolute() else PROJECT_ROOT / path
