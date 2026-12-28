<div align="center">

<p>
  <a href="./README.md">English</a> &nbsp;|&nbsp;
  <a href="./README.zh-CN.md">简体中文</a> &nbsp;|&nbsp;
  <a href="./README.ja.md"><b>日本語</b></a>
</p>

<img src="./docs/images/hero_banner.png" alt="HuaTeng v1.3.2 — 4× RTX 2080 Ti 22GB による Hy4.1-Flash 推論エンジン" width="100%"/>

<br/><br/>

# HuaTeng (`v1.3.2`)

### **改造 RTX 2080 Ti 22GB ×4 枚で 63.5B MoE + 118 GiB DDR4 Engram + 100万トークン文脈 + 172 ms 100K ウォーム TTFT + 最大 504.5 tok/s！**

*`Tencent-Hunyuan/Hy4.1-flash-INT4` 専用にゼロから完全独自設計されたネイティブ C++20 / CUDA SM75 推論エンジン。Python 不要・PyTorch 不要・レジスタスピル 0・数学的ロスレス（TVD = 0）。*

<p>
  <a href="https://github.com/ZackO2o/Hy4.1-Flash-4x2080Ti/releases/tag/v1.3.2"><img src="https://img.shields.io/badge/リリース-v1.3.2-00e5ff?style=for-the-badge" alt="Release v1.3.2"/></a>
  <img src="https://img.shields.io/badge/CUDA-SM75_Turing-10d994?style=for-the-badge&logo=nvidia&logoColor=white" alt="CUDA SM75"/>
  <img src="https://img.shields.io/badge/カーネル監査-0_Spills_|_0_警告-3898ff?style=for-the-badge" alt="0 Spills"/>
  <img src="https://img.shields.io/badge/投機検証-TVD%3D0_完全無劣化-a878ff?style=for-the-badge" alt="TVD=0 Lossless"/>
  <a href="./LICENSE"><img src="https://img.shields.io/badge/ライセンス-MITNC--1.0-fbbc24?style=for-the-badge" alt="MITNC-1.0 License"/></a>
</p>

</div>

---

## HuaTeng が挑む限界

「2018 年の Turing 世代 GPU では、**100万トークン文脈**・**マルチモーダル視覚**・**長文脈エージェント**を備えた次世代 63.5B MoE モデルは実用に耐えない」——そんな常識を **HuaTeng `v1.3.2`** が実測値で覆します。

**100% オリジナルの C++20 と手書き SM75 PTX CUDA カーネル**のみで構成された本エンジンは、22GB 改造 **RTX 2080 Ti × 4 枚**（計 `88 GiB VRAM` + `247 GiB ECC DDR4` + NVLink ペア接続）のハードウェア性能を限界まで引き出し、**`Tencent-Hunyuan/Hy4.1-flash-INT4`**（63.5B 全パラメータ + **118.2 GiB 4層 DDR4 Engram** + **27層 AnyRes-ViT + 3D M-RoPE** + **1,048,576 コンテキスト**）を**精度劣化ゼロ（TVD = 0）**・**100K ウォーム TTFT `172–201 ms`**・**過思考ループゼロ**で稼働させます。

> **実測ハイライト（4× RTX 2080 Ti 22GB 実機計測）：**
> - **シングルストリーム＆超長文脈生成**：コールド最大 **`315.6 tok/s`**（SpecMem ウォーム時 **`504.5 tok/s`**）／コード生成 **`138.8–180.2 tok/s`**（ウォーム **`401.9 tok/s`**）／**211K RULER `128.8 tok/s`（3/3 完全一致）**／**121K コールド `112.3 tok/s`・ウォーム `85.2 tok/s`**（H2 Split-K で `+34%`）／中英散文 **`91.1 / 85.6 tok/s`**
> - **100K–1M 長文脈ブレイクスルー**：**`O(N)` Trie BPE** で 130K トークナイズを **`1,846×` 高速化**（`114.5 s → 62.1 ms`、記号分割は公式完全一致）；**L1 常駐ロスレス FP16 UVA** で 100K–121K KV 復元を **`107×` 高速化**（`308.2 ms → 2.86 ms`）し、**96K–121K ウォーム TTFT を `70–250 s → 172–201 ms`** へ短縮；**1M RULER（`pt=996,158`）**は `3,892.6 tok/s` Prefill（ピーク `4,988 tok/s`）で **3/3 完全一致**
> - **過思考防止＆エージェント精度**：**L1 3/4-Gram 思考ループガード（`0.8 µs`）** ＋ **4 段階 `reasoning_effort`**（`low=512 / medium=1280 / high<=2048 / xhigh=8192`）で `Collatz 996` 思考時間を **`4.6×` 短縮**（`23.31 s → 5.04 s`）；**5 ターン自律バグ修正エージェントを `3.46 s`** で完走（厳格 JSON 型検証・**タグリーク 0%**）
> - **高並列＆低遅延スケジューリング**：**C=8 で `355.8 tok/s`**・**C=16 で `432 tok/s`**／専用 `sched_thread_` により Staggered C=4 で **TTFT `401 ms`・完了 `2,185 ms`（7.7× 高速化）**
> - **ネイティブ 27層 AnyRes-ViT + 3D M-RoPE**：GUI クリック座標 **`(750, 500)` 誤差 0 ピクセル**（初回 `20.6 ms`／SHA-256 キャッシュ **`0.15 ms`**）
> - **単一デフォルト無検閲モデル API**：公開 API は **Rank-2 Uncensor（`3.94 MiB/GPU`・追加遅延 0）** を標準固定した `Hy4.1-flash-INT4` のみをシンプルに公開
> - **外部ランタイム依存ゼロ**：単一ネイティブバイナリ、**コンパイル警告 0**、**レジスタスピル 0 カーネル**、**ウォッチドッグ障害 0**

---

## 実測パフォーマンス＆品質ダッシュボード

<div align="center">
  <img src="./docs/images/benchmarks.png" alt="HuaTeng v1.3.2 パフォーマンス＆品質ダッシュボード" width="100%"/>
</div>

### シングルストリーム＆長文脈生成速度（`TVD = 0` ロスレス投機）

| ワークロード | コールド速度 | ウォーム (SpecMem) | 主な高速化技術 |
| :--- | :---: | :---: | :--- |
| **純粋 M=1 ベースライン** | **`96.6 tok/s`** | — | `10.35 ms/tok` SM75 W4A16 GEMV + NVLink FP16 |
| **中国語 / 英語散文 (`T=0.0`)** | **`91.1` / `85.6 tok/s`** | — | DFly2.1 + Top-32 Cert-INT8 再採点 (`12 µs`) + 高エントロピー `M=1` バイパス |
| **コード生成 (`TTLLRUCache` / `SPSC`)** | **`138.8 – 180.2 tok/s`** | **`201 – 401.9 tok/s`** | DFly2.1 + LC-Head + SpecMem ツリー結合 (`python3` 検証通過) |
| **構造化・連番出力 (`1..100`)** | **`288.1 – 315.6 tok/s`** | **`504.5 tok/s`** | ゼロオーバーヘッド検証 + Lean & `top64` CUDA Graph |
| **121K 文脈デコード (`H2 Split-K S=4`)** | **`112.3 tok/s`** | **`81.3 – 85.2 tok/s`** | 1-Warp/Row H2 共有 Split-K FlashMLA (`draft -49.5%`, `verify -21%`) |
| **211K RULER デコード (`3/3 完全一致`)** | **`128.8 tok/s`** | — | H2 Split-K Hot-VRAM + Tier-2 NUMA UVA + 12/12 DSA Top-K |

### 長文脈ブレイクスルー・Prefill・同時並列スケーリング

| ベンチマーク項目 | 実測値 | 高速化・精度詳細 |
| :--- | :---: | :--- |
| **130K プロンプト BPE トークナイズ** | **`62.1 ms`**（旧 `114.5 s`） | **`1,846×` 高速化** · `O(N)` Trie + ゼロ確保 BPE + 公式記号一致 |
| **100K–121K プレフィックス KV 復元** | **`2.86 – 2.97 ms`**（旧 `308.2 ms`） | **`107×` 高速化** · L1 常駐ロスレス FP16 UVA (`18.2 MiB` 30層 SWA) |
| **96K–121K ウォームエージェント TTFT** | **`172 – 201 ms`**（旧 `70–250 s`） | **`350×+` 短縮** · L1-UVA + 差分 Salience + System/Tools VRAM ピン留め |
| **4K / 12.5K / 142.5K UVA Prefill** | **`4,428` / `4,988` / `4,984 tok/s`** | ネイティブ SM75 W4A8 + NVLink ペアリーダー DSA |
| **1M 3-Needle RULER (`pt=996,158`)** | **`3,892.6 tok/s`** Prefill (`297.6 s`) | **`3/3 完全一致`** · 12-Probe + 18 ステップ二分 DSA + NVLink 配信 |
| **Staggered C=4 (1.5K, 150ms)** | **`401 ms` TTFT** · **`2,185 ms` 完了** | 専用 `sched_thread_` により **7.7× 短縮** |
| **同時並列 C=8 / C=16** | **`355.8 tok/s`** / **`432.0 tok/s`** | `M >= 16` で Cross-PCIe Group-128 INT8 2× 圧縮 AllReduce 稼働 |

---

## リファレンス・ハードウェア構成

| コンポーネント | 実機スペック | HuaTeng における役割 |
| :--- | :--- | :--- |
| **GPU** | **NVIDIA GeForce RTX 2080 Ti 22GB × 4**（計 `88 GiB VRAM`, `SM75`, `280W`） | TP4 INT4/FP16 シャード、SWA-512 FP16 + H2 Split-K Hot-VRAM-INT8 MLA、AnyRes-ViT |
| **GPU インターコネクト** | **NVLink ブリッジ × 2 ペア**（`GPU0⇄1`, `GPU2⇄3` 各 **`51.56 GB/s`**）+ **PCIe Gen3 ×16** | ペア内は完全 FP16 NVLink 通信、ペア間は `M>=16` INT8 2× 圧縮 Split-2Ch AllReduce |
| **CPU** | **Intel Xeon Platinum 8222L @ 3.00 GHz × 2**（36コア / 72スレッド, 2 NUMA） | NUMA 最適化 `<2 µs` メールボックス同期、L1/Tier-2/3 KV・Trie BPE、AVX-512 Engram |
| **メインメモリ** | **256 GB（実効 `247 GiB`）ECC DDR4-2133** | **118.2 GiB** 4層 DDR4 Engram + **L1 FP16 UVA** + **1M** Tier-2 Pinned UVA KV + Tier-3 キャッシュ |
| **ストレージ / OS** | **1 TB NVMe SSD** · **Ubuntu 26.04 LTS** · **CUDA `12.8.93`** · **GCC `15.2`** | Python/PyTorch 不使用の純粋ネイティブ C++20 / CUDA ビルド |

---

## アーキテクチャと 6 段階の実行ロジック

<div align="center">
  <img src="./docs/images/architecture.png" alt="HuaTeng v1.3.2 ハードウェアトポロジ＆実行パイプライン" width="100%"/>
</div>

1. **Stage 1 — ゼロコピー入力、`O(N)` Trie BPE ＆ AnyRes-ViT フロントエンド**
   単一パス `TopLevelJsonIndex` で OpenAI（`/v1/chat/completions`, `/v1/responses`）と Anthropic（`/v1/messages`）を解析。`O(N)` Trie BPE（130K を `62.1 ms`、`1,846×` 高速、記号完全一致）および **27層 AnyRes-ViT + 3D M-RoPE**（`0-px` GUI クリック精度、`0.15 ms` SHA-256 ヒット）を統合。公開 API は Rank-2 無検閲デルタ（`3.94 MiB/GPU`）を標準固定した単一モデル `Hy4.1-flash-INT4` を提供。
2. **Stage 2 — 専用常駐スケジューラ（`sched_thread_`）**
   HTTP スレッドから推論ループを完全分離し、完了したリクエストを即座に返却。動的 Prefill スライシング、短リクエスト優先プリエンプション、1ステップ交錯ペーサー、独立 GPU ストール監視ウォッチドッグを搭載。
3. **Stage 3 — W4A8 Prefill ＆ 4階層 1M-Token KV エンジン**
   **L1 常駐ロスレス FP16 UVA**（`18.2 MiB`、`2.86 ms` / `107×` 復元で 100K ウォーム TTFT `172–201 ms`）、**Tier-1 VRAM**（SWA-512 FP16 + Hot-VRAM-INT8 + System/Tools 最大 `3,072` トークン固定）、**Tier-2 NUMA Pinned UVA**（最大 1M トークン + 12/12 DSA 疎インデクサ）、**Tier-3 差分 Salience + Eviction-Bloom** が連携し、26K〜1M すべてで 3/3 検索を達成。
4. **Stage 4 — ネイティブ SM75 TP4 演算コア ＆ H2 Split-K FlashMLA**
   全 42 層を**スピル 0 の SM75 PTX カーネル**で実行。**H2-Shared Split-K（`S=4`）FlashMLA** が 121K `draft` を `-49.5%`、`verify` を `-21%` 短縮。118.2 GiB DDR4 Engram はドラフト待機時間中に非同期事前計算を重ねて遅延を隠蔽。
5. **Stage 5 — DFly2.1 ロスレス投機ツリー ＆ 事前キャプチャ CUDA Graph**
   DFly2.1 + LC-Head + ConfHead + SpecMem に加え、高エントロピー平直 `M=1` バイパスと **Top-32 Cert-INT8 LM-Head 再採点（`12 µs`）** を適用し、**Coupled Gumbel-Max（`TVD = 0`）** で完全無劣化検証。Lean & `top64` CUDA Graph を起動時に事前キャプチャ。
6. **Stage 6 — 過思考防止ガード、4 経路ツール救済 ＆ ゼロリーク FSM**
   **L1 3/4-Gram 思考ループガード（`0.8 µs`）** と **4 段階 `reasoning_effort`**（`512 / 1280 / 2048 / 8192`）で過思考ループを根絶。スキーマ準拠の厳格 JSON 型変換、4 経路ドリフト救済（DSML / XML / Windows パス保持）、`</think>` 境界クリーンアップにより**タグリーク 0%**を保証。

> 詳細なカーネル仕様は [docs/ARCHITECTURE.md](./docs/ARCHITECTURE.md) を参照してください。

---

## クイックスタート

### モデルダウンロード＆無検閲パック仕様

| モデル / パック | ダウンロードリンク | サイズ / 用途 |
| :--- | :--- | :--- |
| **公式ベースモデル (INT4・必須)** | [Hugging Face (`tencent/Hy4.1-flash-INT4`)](https://huggingface.co/tencent/Hy4.1-flash-INT4) · [ModelScope](https://modelscope.cn/models/Tencent-Hunyuan/Hy4.1-flash-INT4) | ~201 GB (132 shards, 63.5B MoE + Engram + ViT + DFly2.1) |
| **公式ベースモデル (BF16 参照)** | [Hugging Face (`tencent/Hy4.1-flash`)](https://huggingface.co/tencent/Hy4.1-flash) · [ModelScope](https://modelscope.cn/models/Tencent-Hunyuan/Hy4.1-flash) | フル BF16 参照ウェイト |
| **無検閲 INT4 / Rank-2 ソース** | [Hugging Face (`0xMagnus/Hy4.1-flash-INT4-UNCENSORED`)](https://huggingface.co/0xMagnus/Hy4.1-flash-INT4-UNCENSORED) · [`mazinb/Hy4.1-flash-Abliterated`](https://huggingface.co/mazinb/Hy4.1-flash-Abliterated) | 直置換 INT4 または `3.94 MiB` Rank-2 パック抽出元 |

- **単一デフォルト無検閲ポリシー**: `--serve` モードでは `GET /v1/models` が `Hy4.1-flash-INT4` のみを公開し、`3.94 MiB/GPU` Rank-2 パック（`--uncensor-pack`、自動検出対応）を標準固定します（`POST /v1/uncensor` は `403 Forbidden`、外部 `+base` 切替無効；起動時 `--uncensor-off` でベース固定も可能）。
- **Rank-2 パック形式 (`safetensors`)**: 5 つの `F32` テンソル（`u_attn`, `v_attn`, `u_ffn`, `v_ffn` 各 `[42, 2, 3072]`、`scales [42, 3]`）＋任意のドラフト専用アダプタ `HUATENG_DFLY_UNC_PACK`。詳細は **[docs/UNCENSOR_FORMAT.md](./docs/UNCENSOR_FORMAT.md)** を参照してください。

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

# 3. 稼働確認 (version: "1.3.2")
curl -s http://127.0.0.1:8080/health | jq .
```

---

## ライセンス

本プロジェクトは **[MIT + NO CLAUDE License (MITNC-1.0)](./LICENSE)**（`SPDX-License-Identifier: LicenseRef-MITNC-1.0`）のもとで公開されています。

Copyright (c) 2026 **ZackO2o**.

[`LICENSE`](./LICENSE) 第 2 条に規定される除外当事者（Anthropic, PBC およびその関連法人・クローラ・モデル・学習パイプライン）を除き、どなたでも無償で使用・改変・配布・商用利用が可能です。
