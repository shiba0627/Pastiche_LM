# Pastiche_LM

日本語のベース LLM に小説本文を QLoRA で追加学習させ、与えた冒頭や途中から、同じ文体で続きを書かせるローカル専用ツールです。仕様は [SPEC.md](SPEC.md) を見てください。

学習データとモデル重みはリポジトリに含みません（コードと設定だけを公開しています）。

## セットアップ（WSL2 + Ubuntu）

```bash
uv sync                                    # 依存のインストール（torch は CUDA 12.8 版）
cp configs/local.example.yaml configs/local.yaml   # データのパスなどを書く（Git には入らない）
uv run python -m pastiche_lm.check_env     # CUDA と 4bit 読み込みの確認
uv run pytest
```

環境の詳細とメモリの注意は [docs/ENVIRONMENT.md](docs/ENVIRONMENT.md) にあります。

## データの準備

`configs/local.yaml` に PDF のパスを書いてから、順に実行します。出力はすべて `dataset/`（Git に入らない）に置かれ、端末には統計（数値）だけが表示されます。

```bash
uv run python -m pastiche_lm.extract.pdf_text           # PDF → dataset/raw/all.txt（縦書きの列を組み直す）
uv run python -m pastiche_lm.preprocess.clean_narou     # 前付け・前書き・後書き・章の行を除き、話ごとに分ける
uv run python -m pastiche_lm.build_dataset --select-val # val の話を選ぶ（番号を configs/data.yaml に書く）
uv run python -m pastiche_lm.build_dataset              # チャンク分割 → dataset/train/{train,val}.jsonl
```

各段階で本文を含む確認用ファイル（`dataset/raw/extract_review.txt`、`dataset/processed/review.txt`）が作られます。作業者が開いて目視で確認します。

主な方針（設定は [configs/data.yaml](configs/data.yaml)）：
- 正規化に NFKC は使わない。全角英数字・全角記号はそのまま残す。
- 作者の前書き・後書きは学習データから外す（`notes/` に保存。設定で個別に残せる）。
- 区切り線（`－－－` など）は、前後の空白だけを除き、記号と長さはそのまま残す。
- train/val は話の単位で分ける（val は全体の約7%を均等な間隔で選び、番号を設定に固定）。
- チャンクは最大 1024 トークン（BOS/EOS を含む）、重なり 128 トークン以内、行の頭で切り、話をまたがない。話の最後のチャンクに EOS を付ける。

## 進み具合

| フェーズ | 状態 |
|---|---|
| 0. 環境構築 | 済（4bit 読み込みと生成を確認。VRAM ピーク 6.45 GiB、RAM ピーク 17.2 GiB） |
| 0.5 リポジトリ整備 | 済 |
| 1a. PDF 再抽出 | 済（1文字行の割合 0.06%、目視確認で承認） |
| 1b. 整形・話ごとの分割 | 済（285話、目視確認で承認） |
| 2. データセット | 済（train 265話・1,804チャンク、val 20話・140チャンク、トークナイザの往復検査で差分なし） |
| 3. スモーク学習 | 未着手 |
| 4 以降 | 未着手 |
