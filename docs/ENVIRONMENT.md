# 実行環境

## 確認済みの構成（2026-12-06）

| 項目 | 内容 |
|---|---|
| OS | Windows 11 + WSL2（Ubuntu 24.04） |
| GPU | RTX 3060 12GB（WSL の nvidia-smi で認識、ドライバは CUDA 13.3 対応） |
| Python | 3.11（uv で管理） |
| torch | 2.11.0+cu128 |
| transformers | 5.26.0 |
| peft / trl | 0.22.0 / 1.19.0 |
| bitsandbytes | 0.50.2 |
| datasets / accelerate | 5.2.0 / 1.16.0 |
| ベースモデル | `llm-jp/llm-jp-4-8b-base`（Apache 2.0、Llama 系、リビジョン固定） |

正確なバージョンは `uv.lock` に固定してある。

## 確認コマンド

```bash
nvidia-smi                                  # GPU が WSL から見えるか
uv run python -m pastiche_lm.check_env      # CUDA、4bit 読み込み、1文生成、メモリ使用量
```

## ベースモデルについて
- トークナイザが独自コード（`llmjp4_tokenizer.py`）を使うため、`trust_remote_code: true` にしている。中身は `LlamaTokenizerFast` の小さな拡張で、ファイル操作や通信はしないことを確認した。コードが後から変わらないよう、`configs/train_qlora.yaml` でリビジョンを固定している。
- 重みは約17GB。初回実行時に `~/.cache/huggingface/` にダウンロードされる。
- transformers 5.x は、指定しないと Hub から高速化カーネル（liger-kernels など）を自動でダウンロードして使う。これは実行時に C コンパイラで Triton のコードをビルドするため、コンパイラがないと生成の途中で `Failed to find C compiler` で落ちる。確認していない外部コードを動かさないためにも、`configs/train_qlora.yaml` の `model.use_hub_kernels: false` で止めている。

## check_env の実測値（2026-12-06）

条件：`use_hub_kernels: false`、WSL のメモリ 24GB（`free -h` で 23Gi）、gcc 13.3.0 あり。生成は貪欲法で 60 トークン。

| 項目 | 値 |
|---|---|
| 結果 | 読み込み・生成とも成功（終了コード 0） |
| モデル読み込み時間 | 約37秒（重みはキャッシュ済み）。全体で約49秒 |
| RAM ピーク（プロセス、`ru_maxrss`） | 17.2 GiB（読み込み中）。読み込み後は 1.2 GiB、生成後は 1.7 GiB |
| VRAM ピーク（PyTorch の割り当て） | 6.45 GiB（読み込み後 6.36 GiB） |
| VRAM ピーク（`nvidia-smi`、GPU 全体） | 7.7 GiB（7869 MiB）。CUDA コンテキストや Windows の表示分（開始前で約 1.1 GiB）を含む |

- RAM のピークは読み込み中の一時的なもので、既定の上限（約15GB）を超えている。このため、下の `memory=24GB` の設定は必須とする。
- Hub カーネルは使われていない。`~/.cache/huggingface/hub/` に `kernels--kernels-community--*` が残っているが、更新日時は設定でオフにする前の実行のもので、今回の実行では取得されていない。
- 学習時は、ここに LoRA の重み、オプティマイザの状態、活性化（gradient checkpointing あり）が加わる。VRAM の残り（約 4GB）に収まるかは学習のスモークテストで確かめる。

## 学習時の実測値（スモークテスト、2026-12-06）

条件：max_seq_len 1024、バッチ 1 × 勾配累積 16、LoRA r 16（全線形層、4,194万パラメータ）、bf16、
paged_adamw_8bit、gradient checkpointing あり。

| 設定 | VRAM 割り当て | VRAM 予約 | nvidia-smi ピーク | 1ステップ |
|---|---|---|---|---|
| `prepare_model_for_kbit_training` を使う | 13.95 GiB | — | 12GB を超えて共有メモリに溢れた | 240秒以上 |
| 手動で gradient checkpointing（`kbit_prepare: manual`） | 9.24 GiB | 14.46 GiB | 12,007 MiB | 43.4秒 |
| 上 + `PYTORCH_ALLOC_CONF=expandable_segments:True`（採用） | 9.23 GiB | 10.13 GiB | 11,454 MiB | 41.2秒（370 トークン/秒） |

- `prepare_model_for_kbit_training` は、量子化されていない層（埋め込み・出力層・正規化層）を fp32 に変える。このモデルは語彙が約20万あるため、これだけで 12GB に収まらなくなる。そのため、bf16 のまま gradient checkpointing と入力の勾配だけを手で有効にしている。
- `expandable_segments` は、メモリの断片化を減らして、予約量を割り当て量に近づける。`train.py` の先頭（torch の import より前）で設定している。
- 学習中のメインメモリは、プロセスで約 2.0 GiB。モデルの読み込み中のピーク（17.3 GiB）が最大。
- 1回の評価（40チャンク）は約34秒、全 val（140チャンク）は約116秒かかる。
- 本学習（226ステップ）は、評価を含めて約2時間45分の見込み。
- Windows の表示などで、学習前から VRAM を約 0.8 GiB 使っている。学習中はブラウザなど GPU を使うアプリを閉じる。

## メモリについて
WSL が使えるメモリは、既定では PC のメモリ（32GB）の半分（約15GB）になる。重みのファイルを1つずつ読みながら量子化しても、上の実測では読み込み中に RAM が 17.2 GiB まで増えるので、既定の上限では足りない。

Windows 側で `%UserProfile%\.wslconfig` を作り、次のように書く（読み込み中にプロセスが `Killed` で落ちるのは、この上限に当たったとき）。

```ini
[wsl2]
memory=24GB
```

保存したら、PowerShell で `wsl --shutdown` を実行して WSL を再起動する。

## PowerShell から WSL のコマンドを渡すときの注意
PowerShell から `wsl.exe ... bash -s` に文字列をパイプで渡すと、改行が CRLF になり、bash がうまく動かない。スクリプトは LF 改行のファイルに書いて、`wsl.exe -- bash <ファイル>` で実行する。
