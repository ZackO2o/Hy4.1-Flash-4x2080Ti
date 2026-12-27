<div align="center">

<p>
  <a href="./README.md">English</a> &nbsp;|&nbsp;
  <a href="./README.zh-CN.md">简体中文</a> &nbsp;|&nbsp;
  <a href="./README.ja.md"><b>日本語</b></a>
</p>

<img src="./docs/images/hero_banner.png" alt="HuaTeng v1.0.0 — 4× RTX 2080 Ti 22GB による Hy4.1-Flash 推論エンジン" width="100%"/>

<br/><br/>

# HuaTeng (`v1.2.1`)

### **改造 RTX 2080 Ti 22GB ×4 枚で 63.5B MoE + 118 GiB DDR4 Engram + 100万トークン文脈 + ネイティブ視覚を最大 504 tok/s で駆動！**

*`Tencent-Hunyuan/Hy4.1-flash-INT4` 専用にゼロから完全独自設計されたネイティブ C++20 / CUDA SM75 推論エンジン。Python 不要・PyTorch 不要・レジスタスピル 0・数学的ロスレス（TVD = 0）。*

<p>
  <a href="https://github.com/ZackO2o/Hy4.1-Flash-4x2080Ti/releases/tag/v1.2.1"><img src="https://img.shields.io/badge/リリース-v1.2.1-00e5ff?style=for-the-badge" alt="Release v1.2.1"/></a>
  <img src="https://img.shields.io/badge/CUDA-SM75_Turing-10d994?style=for-the-badge&logo=nvidia&logoColor=white" alt="CUDA SM75"/>
  <img src="https://img.shields.io/badge/カーネル監査-0_Spills_|_0_警告-3898ff?style=for-the-badge" alt="0 Spills"/>
  <img src="https://img.shields.io/badge/投機検証-TVD%3D0_完全無劣化-a878ff?style=for-the-badge" alt="TVD=0 Lossless"/>
  <a href="./LICENSE"><img src="https://img.shields.io/badge/ライセンス-MITNC--1.0-fbbc24?style=for-the-badge" alt="MITNC-1.0 License"/></a>
</p>

</div>

---

## HuaTeng が挑む限界

「2018 年の Turing 世代 GPU では、**100万トークン文脈**・**マルチモーダル視覚**・**エージェント向けツール呼び出し**を備えた次世代 63.5B MoE モデルは動かない」——そんな常識を **HuaTeng `v1.0.0`** が実測値で覆します。

**100% オリジナルの C++20 と手書き SM75 PTX CUDA カーネル**のみで構成された本エンジンは、22GB 改造 **RTX 2080 Ti × 4 枚**（計 `88 GiB VRAM` + `247 GiB ECC DDR4` + NVLink ペア接続）のハードウェア性能を限界まで引き出し、**`Tencent-Hunyuan/Hy4.1-flash-INT4`**（63.5B 全パラメータ + **118.2 GiB 4層 DDR4 Engram** + **27層 AnyRes-ViT + 3D M-RoPE** + **1,048,576 コンテキスト**）を**精度劣化ゼロ（TVD = 0）**で稼働させ、**本番 E2E テスト 14/14 全項目合格**を達成しました。

> **実測ハイライト（4× RTX 2080 Ti 22GB 実機計測）：**
> - **シングルストリーム生成**：コールド最大 **`315.6 tok/s`**（SpecMem ウォームヒット時 **`504.5 tok/s`**）／コード生成 **`151.5–180.2 tok/s`**（ウォーム **`401.9 tok/s`**）／中国語散文 **`91.1 tok/s`**・英語散文 **`85.2 tok/s`**
> - **Prefill ＆ 1M 長文脈検索**：12.5K UVA Prefill **`4,988 tok/s`**／**26K**（`4,910 tok/s` Prefill・`98.0 tok/s` Hot-VRAM-INT8 Decode）および **52K**（`475 ms` ウォーム復元）3-Needle 検索で **3/3 完全一致**
> - **高並列＆低遅延スケジューリング**：**C=16 並列時 `432 tok/s`**（C=8 時 `331 tok/s`）／専用スケジューラスレッド `sched_thread_` により Staggered C=4 で **TTFT `401 ms`・完了時間 `2,185 ms`（7.7 倍高速化）**
> - **ネイティブ 27層 AnyRes-ViT + 3D M-RoPE**：`vision_box_2d` 空間座標誤差 **0 ピクセル**（初回 `20.6 ms`／SHA-256 キャッシュヒット **`0.15 ms`**）
> - **Rank-2 Uncensor ホット切替**：わずか **`3.94 MiB/GPU`**、デフォルト有効かつリクエスト単位で無停止トグル可能
> - **外部ランタイム依存ゼロ**：単一ネイティブバイナリ、**コンパイル警告 0**、**レジスタスピル 0 カーネル**、起動時 CUDA Graph キャプチャわずか **`220 ms`**

---

## 実測パフォーマンス＆品質ダッシュボード

<div align="center">
  <img src="./docs/images/benchmarks.png" alt="HuaTeng v1.0.0 パフォーマンス＆品質ダッシュボード" width="100%"/>
</div>

### シングルストリーム生成速度（`TVD = 0` ロスレス投機）

| ワークロード | コールド速度 | ウォーム (SpecMem) | 主な高速化技術 |
| :--- | :---: | :---: | :--- |
| **純粋 M=1 ベースライン** | **`96.6 tok/s`** | — | `10.35 ms/tok` SM75 W4A16 GEMV + NVLink FP16 |
| **中国語散文 (`T=0.0` / `0.7`)** | **`91.1` / `83.0 tok/s`** | — | DFly2.1 (`1.36 ms`) + Top-32 Cert-INT8 LM-Head 再採点 (`12 µs`) |
| **英語散文 (`T=0.0` / `0.7`)** | **`85.2` / `84.2 tok/s`** | — | Coupled Gumbel-Max 完全無劣化検証 (`TVD = 0`) |
| **コード生成 (Python / C++20)** | **`151.5 – 180.2 tok/s`** | **`201 – 401.9 tok/s`** | DFly2.1 + LC-Head + SpecMem ツリー結合 |
| **構造化・連番出力 (`1..100`)** | **`288.1 – 315.6 tok/s`** | **`504.5 tok/s`** | ゼロオーバーヘッド検証 + 軽量 CUDA Graph |

### Prefill・1M 長文脈・同時並列スケーリング

| ベンチマーク項目 | 実測値 | 精度・レイテンシ詳細 |
| :--- | :---: | :--- |
| **4K Prefill** | **`4,427.5 tok/s`** | `917 ms`（SM75 W4A8 チャンク並列） |
| **12.5K UVA Prefill** | **`4,988 tok/s`** | ピーク持続スループット |
| **26K 3-Needle (`pt=26,081`)** | **`4,910 tok/s`** Prefill · **`98.0 tok/s`** Decode | **3/3 完全一致** · Tier-3 ウォーム復元 `441 ms` |
| **52K 3-Needle (`pt=52,080`)** | **`~4,900 tok/s`** Prefill | **3/3 完全一致** · Tier-3 ウォーム復元 `475 ms` |
| **Staggered C=4 (1.5K, 150ms)** | **`401 ms` TTFT** · **`2,185 ms` 完了** | 専用 `sched_thread_` により **7.7× 短縮** |
| **同時並列 C=8 / C=16** | **`331 tok/s`** / **`432 tok/s`** | `M >= 16` で Cross-PCIe Group-128 INT8 2× 圧縮 AllReduce 稼働 |

---

## リファレンス・ハードウェア構成

| コンポーネント | 実機スペック | HuaTeng における役割 |
| :--- | :--- | :--- |
| **GPU** | **NVIDIA GeForce RTX 2080 Ti 22GB × 4**（計 `88 GiB VRAM`, `SM75`, `280W`） | TP4 INT4/FP16 シャード、SWA-512 FP16 + Hot-VRAM-INT8 MLA KV、AnyRes-ViT |
| **GPU インターコネクト** | **NVLink ブリッジ × 2 ペア**（`GPU0⇄1`, `GPU2⇄3` 各 **`51.56 GB/s`**）+ **PCIe Gen3 ×16** | ペア内は完全 FP16 NVLink 通信、ペア間は `M>=16` INT8 2× 圧縮 Split-2Ch AllReduce |
| **CPU** | **Intel Xeon Platinum 8222L @ 3.00 GHz × 2**（36コア / 72スレッド, 2 NUMA） | NUMA 最適化 `<2 µs` メールボックス同期、Tier-2/3 KV 管理、AVX-512 Engram 参照 |
| **メインメモリ** | **256 GB（実効 `247 GiB`）ECC DDR4-2133** | **118.2 GiB** 4層 DDR4 Engram + **1M 文脈** Tier-2 Pinned UVA KV + Tier-3 キャッシュ |
| **ストレージ / OS** | **1 TB NVMe SSD** · **Ubuntu 26.04 LTS** · **CUDA `12.8.93`** · **GCC `15.2`** | Python/PyTorch 不使用の純粋ネイティブ C++20 / CUDA ビルド |

---

## アーキテクチャと 6 段階の実行ロジック

<div align="center">
  <img src="./docs/images/architecture.png" alt="HuaTeng v1.0.0 ハードウェアトポロジ＆実行パイプライン" width="100%"/>
</div>

1. **Stage 1 — マルチプロトコル API ゲートウェイ ＆ AnyRes-ViT 視覚フロントエンド**
   OpenAI（`/v1/chat/completions`, `/v1/responses`）および Anthropic（`/v1/messages`）をネイティブ処理。画像は **27層 AnyRes-ViT + 3D M-RoPE** で高速エンコード（初回 `20.6 ms`／SHA-256 キャッシュ `0.15 ms`）。Rank-2 Uncensor デルタ（`3.94 MiB/GPU`）もリクエスト毎に即時切替可能。
2. **Stage 2 — 専用常駐スケジューラ（`sched_thread_`）**
   HTTP スレッドから推論ループを完全分離し、完了したリクエストを即座に返却。動的 Prefill スライシング、短リクエスト優先プリエンプション、1ステップ交錯ペーサーにより、並列環境でも低 TTFT を維持。
3. **Stage 3 — ハイブリッド W4A8 Prefill ＆ 3階層 1M-Token KV エンジン**
   **Tier-1 VRAM**（SWA-512 FP16 + Hot-VRAM-INT8 MLA）、**Tier-2 NUMA Pinned UVA**（最大 1M トークン + 12/12 DSA 疎インデクサ）、**Tier-3 ホストプレフィックスキャッシュ**（2-Pass Salience Guard + Eviction-Bloom により長文中の希少情報を完全保護）がシームレスに連動。
4. **Stage 4 — ネイティブ SM75 TP4 演算コア ＆ 非同期 DDR4 Engram**
   全 42 層（12 DSA-MLA + 30 SWA-512, 128E/16A MoE）を**スピル 0 の SM75 PTX カーネル**で並列実行。118.2 GiB DDR4 Engram はドラフト待機時間中にルート事前計算を重ねて遅延を隠蔽。
5. **Stage 5 — DFly2.1 ロスレス投機ツリー ＆ 軽量 CUDA Graph**
   DFly2.1 + LC-Head + ConfHead + SpecMem による分岐ツリーを **Top-32 Cert-INT8 LM-Head 再採点カーネル（`12 µs`）** で高精度化し、**Coupled Gumbel-Max（`TVD = 0`）** で数学的に無劣化検証。起動時 `220 ms` で主要グラフを事前キャプチャ。
6. **Stage 6 — ゼロリーク DSML / ツール呼び出し FSM ＆ 決定論的ストリーミング**
   全角・半角混在 DSML タグを完全遮断（リーク率 0%）、生成領域限定の反復ペナルティ、フェーズ別 32-gram ループ検知、比例思考バジェット＋文末ソフトクローズにより、長大な SVG やコードも確実に `stop` で完走。

> 詳細なカーネル仕様は [docs/ARCHITECTURE.md](./docs/ARCHITECTURE.md) を参照してください。

---

## クイックスタート

### モデルダウンロード＆無検閲パック仕様

| モデル / パック | ダウンロードリンク | サイズ / 用途 |
| :--- | :--- | :--- |
| **公式ベースモデル (INT4・必須)** | [Hugging Face (`tencent/Hy4.1-flash-INT4`)](https://huggingface.co/tencent/Hy4.1-flash-INT4) · [ModelScope](https://modelscope.cn/models/Tencent-Hunyuan/Hy4.1-flash-INT4) | ~201 GB (132 shards, 63.5B MoE + Engram + ViT + DFly2.1) |
| **公式ベースモデル (BF16 参照)** | [Hugging Face (`tencent/Hy4.1-flash`)](https://huggingface.co/tencent/Hy4.1-flash) · [ModelScope](https://modelscope.cn/models/Tencent-Hunyuan/Hy4.1-flash) | フル BF16 参照ウェイト |
| **無検閲 INT4 / Rank-2 ソース** | [Hugging Face (`0xMagnus/Hy4.1-flash-INT4-UNCENSORED`)](https://huggingface.co/0xMagnus/Hy4.1-flash-INT4-UNCENSORED) · [`mazinb/Hy4.1-flash-Abliterated`](https://huggingface.co/mazinb/Hy4.1-flash-Abliterated) | 直置換 INT4 または `3.94 MiB` Rank-2 スイッチ抽出元 |

- **Rank-2 Uncensor パック形式 (`--uncensor-pack`, `3.94 MiB/GPU`)**: `safetensors` に 5 つの `F32` テンソル（`u_attn`, `v_attn`, `u_ffn`, `v_ffn` 各 `[42, 2, 3072]` および `scales [42, 3]` = `[attn, shared_ffn, routed_ffn]`）を格納（標準構成 `L05..L41 = [1, 1, 0]`）。任意のドラフト専用アダプタ `HUATENG_DFLY_UNC_PACK`（`dfly_unc_A [R, 3072]`, `dfly_unc_B [3072, R]`, `dfly_unc_bias [3072]`）にも対応。
- **動的切替**: モデル名エイリアス（`+uncensored` / `+base` / `+stock`）、リクエスト毎の `"uncensored": true|false`、および `GET/POST /v1/uncensor` に対応。詳細仕様は **[docs/UNCENSOR_FORMAT.md](./docs/UNCENSOR_FORMAT.md)** を参照してください。

```bash
# 0. 公式 INT4 モデルをダウンロード
hf download tencent/Hy4.1-flash-INT4 --local-dir /data/models/Hy4.1-flash-INT4

# 1. クローン＆ネイティブビルド（0 警告・0 スピル）
git clone https://github.com/ZackO2o/Hy4.1-Flash-4x2080Ti.git
cd Hy4.1-Flash-4x2080Ti
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build -j$(nproc)

# 2. ハードウェア最適化（任意）＆ サーバー起動（1M コンテキスト）
sudo ./scripts/hw_tune.sh
HUATENG_UNCENSOR_PATH=/data/adapters/hy41_uncensor_r2_magnus.safetensors \
  ./scripts/start_huateng.sh /data/models/Hy4.1-flash-INT4 8080 1048576

# 3. 稼働確認
curl -s http://127.0.0.1:8080/health | jq .
```

---

## ライセンス

本プロジェクトは **[MIT + NO CLAUDE License (MITNC-1.0)](./LICENSE)**（`SPDX-License-Identifier: LicenseRef-MITNC-1.0`）のもとで公開されています。

Copyright (c) 2026 **ZackO2o**.

[`LICENSE`](./LICENSE) 第 2 条に規定される除外当事者（Anthropic, PBC およびその関連法人・クローラ・モデル・学習パイプライン）を除き、どなたでも無償で使用・改変・配布・商用利用が可能です。
