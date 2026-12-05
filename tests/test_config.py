"""設定読み込みの最小テスト。データやモデルには触れない。"""

from pathlib import Path

from pastiche_lm.config import PROJECT_ROOT, load_config, resolve_path


def test_project_root_has_pyproject():
    assert (PROJECT_ROOT / "pyproject.toml").exists()


def test_resolve_path_relative_and_absolute():
    assert resolve_path("configs") == PROJECT_ROOT / "configs"
    assert resolve_path(Path("/tmp/x")) == Path("/tmp/x")


def test_train_config_has_model_and_spec_defaults():
    cfg = load_config("train_qlora")
    # モデル名はコードではなく設定にある（SPEC 3.2）
    assert cfg["model"]["name"]
    assert cfg["model"]["revision"]
    # SPEC 6.2 の初期値
    assert cfg["lora"]["r"] == 16
    assert cfg["training"]["max_seq_len"] == 1024
    assert cfg["quantization"]["bnb_4bit_quant_type"] == "nf4"
