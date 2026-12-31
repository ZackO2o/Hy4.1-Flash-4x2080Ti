<div align="center">

<p>
  <a href="./README.md">English</a> &nbsp;|&nbsp;
  <a href="./README.zh-CN.md">简体中文</a> &nbsp;|&nbsp;
  <a href="./README.ja.md"><b>日本語</b></a>
</p>

<img src="./docs/images/hero_banner.png" alt="HuaTeng v1.5.2 — 4× RTX 2080 Ti 22GB による Hy4.1-Flash 推論エンジン" width="100%"/>

<br/><br/>

# HuaTeng (`v1.5.2`)

### **改造 RTX 2080 Ti 22GB ×4 枚で 63.5B MoE + 118 GiB Engram + 1M 文脈 + 英中散文 112.2–129.4 tok/s + 305.0 リファクタリング + 469.8 C=16 + 103 ms 82K–100K TTFT + 70.7 tok/s 32K マルチモーダル + 109K エージェント耐性！**

*`Tencent-Hunyuan/Hy4.1-flash-INT4` 専用にゼロから完全独自設計されたネイティブ C++20 / CUDA SM75 推論エンジン。Python 不要・PyTorch 不要・レジスタスピル 0・数学的ロスレス（TVD = 0）。*

<p>
  <a href="https://github.com/ZackO2o/Hy4.1-Flash-4x2080Ti/releases/tag/v1.5.2"><img src="https://img.shields.io/badge/リリース-v1.5.2-00e5ff?style=for-the-badge" alt="Release v1.5.2"/></a>
  <img src="https://img.shields.io/badge/NVIDIA_CUDA-4x_RTX_2080_Ti_SM75-10d994?style=for-the-badge&logo=nvidia&logoColor=white" alt="CUDA SM75"/>
  <a href="#amd-radeon-rx-7900-xtx-rdna-3-gfx1100-エディション"><img src="https://img.shields.io/badge/AMD_ROCm_7.1-2%2F3%2F4x_RX_7900_XTX_gfx1100-ff3b5c?style=for-the-badge&logo=amd&logoColor=white" alt="AMD ROCm RDNA 3"/></a>
  <img src="https://img.shields.io/badge/カーネル監査-0_Spills_|_0_警告-3898ff?style=for-the-badge" alt="0 Spills"/>
  <img src="https://img.shields.io/badge/投機検証-TVD%3D0_完全無劣化-a878ff?style=for-the-badge" alt="TVD=0 Lossless"/>
  <a href="./LICENSE"><img src="https://img.shields.io/badge/ライセンス-MITNC--1.0-fbbc24?style=for-the-badge" alt="MITNC-1.0 License"/></a>
</p>

</div>

---

## HuaTeng が挑む限界

「2018 年の Turing 世代 GPU では、**100万トークン文脈**・**マルチモーダル視覚**・**長文脈エージェント**を備えた次世代 63.5B MoE モデルは実用に耐えない」——そんな常識を **HuaTeng `v1.5.2`** が実測値で覆します。

**100% オリジナルの C++20 と手書き SM75 PTX CUDA カーネル**のみで構成された本エンジンは、22GB 改造 **RTX 2080 Ti × 4 枚**（計 `88 GiB VRAM` + `247 GiB ECC DDR4` + NVLink ペア接続）のハードウェア性能を限界まで引き出し、**`Tencent-Hunyuan/Hy4.1-flash-INT4`**（63.5B 全パラメータ + **118.2 GiB 4層 DDR4 Engram** + **27層 AnyRes-ViT + 3D M-RoPE** + **1,048,576 コンテキスト**）を**精度劣化ゼロ（TVD = 0）**・**全 120K 語彙 DFly2.1 ＋ 30層 H2 SWA Split-K**・**コールドリファクタリング `305.0 tok/s`**・**109K エージェント 4K システム固定＆ループ遮断**で稼働させます。

> **実測ハイライト（4× RTX 2080 Ti 22GB 実機計測 — `v1.5.2` 本番安定検証通過）：**
> - **散文 112–129 tok/s 突破＆高並列・長文脈新記録**：英語コールド散文 **`104.4–112.2 tok/s`**／中国語 **`110.2–129.4 tok/s`**／コード生成 **`169.3 tok/s`**／**リファクタリング `305.0 tok/s`**／**C=16 短文バースト `462.5–469.8 tok/s`（平均 TTFT `258 ms`）**／**単一 Launch Varlen Packed C=16 Prefill `4,587 tok/s`（`16/16` 完全一致）**／81K Prefill **`5,614 tok/s`**・82K–100K ウォーム **`102.6 ms` / `159.0–170.4 tok/s`**
> - **109K 長文脈コーディングエージェント完全対策（`v1.5.2` 新機能）**：16K スキャンによる **4,096 トークン System＋`# Tools` ピン留め**・ウォーム時 **`10,476` フルスロット維持（`114 ms` / `123 tok/s`）**・**6,144 トークン直近連続ウィンドウ**・**`prev8` 全語彙 `DSM`/`<` ドリフト遮断**・**クロスターン `A→B→A→B` ループ自動解除**・**25 秒 `SIGTERM` グレースフルドレイン**
> - **32K–1M マルチモーダル高速化＆過思考抜本修正**：1-Pass TC DSA ＋ NVLink 双方向配信 ＋ 非同期 Engram ＋ **10,560 スロット Hot-VRAM-INT8** により 30K マルチモーダルが **Prefill `2,984 tok/s`・Decode `68.4–70.7 tok/s`（`7.1×` 高速化・RGB＋3/3 針一致）**；SVG 誤停止・標準 `finish_reason="length"` 規約も完全解決
> - **軽量クリーンビルド＆ゼロ障害**：**コンパイル警告 0**、**レジスタスピル 0**、**ウォッチドッグ障害 0**

---

## 実測パフォーマンス＆品質ダッシュボード

<div align="center">
  <img src="./docs/images/benchmarks.png" alt="HuaTeng v1.5.2 パフォーマンス＆品質ダッシュボード" width="100%"/>
</div>

### シングルストリーム＆長文脈生成速度（`TVD = 0` ロスレス投機）

| ワークロード | コールド速度 | ウォーム (SpecMem / L1-UVA) | 主な高速化技術 |
| :--- | :---: | :---: | :--- |
| **中国語 / 英語散文 (`T=0.0`)** | **`129.4` / `112.2 tok/s`** | — | 全 120K DFly2.1 + `M<=8` 融合 MLA + 非同期 SpecMem |
| **コード生成 / リファクタリング** | **`169.3` / `305.0 tok/s`** | **`401.9 tok/s`** | 全 120K 語彙 + SpecMem v2 テールチェーン |
| **構造化・連番出力 (`1..100`)** | **`304.6 tok/s`** | **`430.2 – 504.5 tok/s`** | ゼロオーバーヘッド検証 + Lean & `top64` CUDA Graph |
| **109K コーディングエージェント (`5K Sys`)** | **`4,815–5,137` PF** | **`114 ms` / `123.0 tok/s`** | **`pin_sys=4096`** + フル `10,476` スロット + `6K` 直近窓 + `A→B` 解除 |
| **82K–100K RULER (`3/3 完全一致`)** | **`5,068–5,614` PF** | **`102.6 ms` / `159–170 tok/s`** | L1-UVA (`2.9 ms`) + Hot-VRAM-INT8 + Eviction-Bloom |
| **32K マルチモーダル (`Image + 29K`)** | **`2,984` PF / `70.7 tok/s`** | — | 1-Pass TC DSA + NVLink Twin + 非同期 Engram（**`7.1×` 高速化**） |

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
  <img src="./docs/images/architecture.png" alt="HuaTeng v1.5.2 ハードウェアトポロジ＆実行パイプライン" width="100%"/>
</div>

1. **Stage 1 — ゼロコピー入力、`O(N)` Trie BPE ＆ AnyRes-ViT フロントエンド**
   単一パス `TopLevelJsonIndex` で OpenAI（`/v1/chat/completions`, `/v1/responses`）と Anthropic（`/v1/messages`）を解析。`O(N)` Trie BPE（130K を `62.1 ms`、`1,846×` 高速、記号完全一致）および **27層 AnyRes-ViT + 3D M-RoPE**（`0-px` GUI クリック精度、`0.15 ms` SHA-256 ヒット）を統合。公開 API は Rank-2 無検閲デルタ（`3.94 MiB/GPU`）を標準固定した単一モデル `Hy4.1-flash-INT4` を提供。
2. **Stage 2 — 専用常駐スケジューラ（`sched_thread_`）**
   HTTP スレッドから推論ループを完全分離し、完了したリクエストを即座に返却。動的 Prefill スライシング、短リクエスト優先プリエンプション、1ステップ交錯ペーサー、独立 GPU ストール監視ウォッチドッグを搭載。
3. **Stage 3 — W4A8 Prefill ＆ 4階層 1M-Token KV エンジン**
   **L1 常駐ロスレス FP16 UVA**（`18.2 MiB`、`2.89 ms` / `107×` 復元で 82K–109K ウォーム TTFT `103–122 ms`）、**Tier-1 VRAM**（SWA-512 FP16 + `10,560` スロット Hot-VRAM-INT8 + System/`# Tools` 最大 **`4,096` トークン固定**＋直近 **`6,144` トークン連続窓**）、**Tier-2 NUMA Pinned UVA**（最大 1M トークン + 12/12 DSA 疎インデクサ）、**Tier-3 差分 Salience + Eviction-Bloom** が連携し、26K〜1M すべてで 3/3 検索を達成。
4. **Stage 4 — ネイティブ SM75 TP4 演算コア ＆ H2 Split-K FlashMLA**
   全 42 層を**スピル 0 の SM75 PTX カーネル**で実行。**H2-Shared Split-K（`S=4`）FlashMLA** が 121K `draft` を `-49.5%`、`verify` を `-21%` 短縮。118.2 GiB DDR4 Engram はドラフト待機時間中に非同期事前計算を重ねて遅延を隠蔽。
5. **Stage 5 — DFly2.1 ロスレス投機ツリー ＆ 事前キャプチャ CUDA Graph**
   DFly2.1 + LC-Head + ConfHead + SpecMem に加え、高エントロピー平直 `M=1` バイパスと **Top-32 Cert-INT8 LM-Head 再採点（`12 µs`）** を適用し、**Coupled Gumbel-Max（`TVD = 0`）** で完全無劣化検証。Lean & `top64` CUDA Graph を起動時に事前キャプチャ。
6. **Stage 6 — 過思考防止ガード、4 経路ツール救済 ＆ ゼロリーク FSM**
   **L1 3/4-Gram 思考ループガード（`0.8 µs`）** と **4 段階 `reasoning_effort`**（`512 / 1280 / 2048 / 8192`）で過思考ループを根絶。スキーマ準拠の厳格 JSON 型変換、4 経路ドリフト救済（DSML / XML / Windows パス保持）、`</think>` 境界クリーンアップにより**タグリーク 0%**を保証。

> 詳細なカーネル仕様は [docs/ARCHITECTURE.md](./docs/ARCHITECTURE.md) を参照してください。

---

## AMD Radeon RX 7900 XTX (RDNA 3 `gfx1100`) エディション

> **単一コードベースでデュアルプラットフォーム対応・CUDA 経路への影響ゼロ**：HuaTeng は **AMD ROCm 7.1（`-DHUATENG_USE_HIP=ON -DAMDGPU_TARGETS=gfx1100`）** をネイティブサポートし、**RDNA 3 ハードウェア WMMA + 0-LDS DPP**・**2 / 3 / 4 GPU 汎用テンソル並列**・**100% ロスレス 41 層グローバル Expert-LRU Hot VRAM キャッシュ**・**厳密順序付き `uint4` Posted-Write P2P Prefill AllReduce（`20.2 GB/s/GPU`、DDR4 ゼロ）** を統合しました。NVIDIA `4× RTX 2080 Ti` 構成とは明確に分離した実測値とレシピを提供します。

<div align="center">
  <img src="./docs/images/amd_vs_nvidia_benchmarks.png" alt="HuaTeng AMD RX 7900 XTX vs NVIDIA RTX 2080 Ti 実測比較" width="100%"/>
</div>

### 実測比較：NVIDIA `4× RTX 2080 Ti` vs AMD `2× / 3× / 4× RX 7900 XTX`

| ベンチマーク項目 | NVIDIA `4× RTX 2080 Ti 22GB` (CUDA · 41/41 VRAM) | AMD `3× RX 7900 XTX 24GB` (ROCm · **410/512 Expert-LRU**) | AMD `2× RX 7900 XTX 24GB` (ROCm · **249/512 Expert-LRU**) | AMD `4× RX 7900 XTX 24GB` (ROCm · **512/512 VRAM** · *予測*) |
| :--- | :---: | :---: | :---: | :---: |
| **VRAM / MoE 階層** | `88 GiB` · `41/41` VRAM | `72 GiB` · **`410/512/L` VRAM (80.1%) + LRU** | `48 GiB` · **`249/512/L` VRAM (48.6%) + LRU** | `96 GiB` · **`512/512/L` 100% VRAM** |
| **ベース / 投機デコード** | **`129.4` ZH / `112.2` EN** | **`52.1` Base · `59.7` ZH · `68.4` Code** | **`27.0` Base · `33.9` ZH · `31.9` Code** | *~115–150+ tok/s* |
| **コード編集 / リファクタリング** | **`305.0 tok/s`** | **`163.8 tok/s`** (`6.07 tok/step`) | **`73.2 tok/s`** (`4.94 tok/step`) | *~280–340+ tok/s* |
| **連続バッチ `C=4` / `C=8`** | `~220+` / **`355.8 agg tok/s`** | **`121.9`** / **`191.1 agg tok/s`** | **`47.3`** / **`59.6 agg tok/s`** | *~240+ / ~350–420+ tok/s* |
| **Cold Prefill `N=2048` / `4096`** | **`4,428 tok/s`** (`5,614` @ 81K) | **`2,204.7`** / **`2,468.9 tok/s`** (**`3.1×`**) | **`761.1`** / **`902.4 tok/s`** | *~4,000–4,800+ tok/s* |
| **Warm SWA-Bridge `N=4096`** | `103 ms` @ 82K L1-UVA | **`22,786.1 tok/s`** (`179.8 ms`) | **`8,023.8 tok/s`** (`510.5 ms`) | *~28,000+ tok/s* |
| **本番 HTTP 監査・精度一致** | **100% PASS** (`v1.5.2`) | **12 / 12 PASS** (`18.6K` 針 **`2,052 tok/s`**) | **TP2==TP3 完全ビット一致** (`45813`/`54403`) | プラグ＆プレイ (`--tp 4`) |

<div align="center">
  <img src="./docs/images/amd_rdna3_architecture.png" alt="HuaTeng AMD RDNA 3 ハードウェアトポロジ＆2/3/4 GPU レシピ" width="100%"/>
</div>

- **AMD リファレンス構成（EPYC 7K62 + 256 GB DDR4-2133 + 3× RX 7900 XTX 24GB PCIe 4.0 x16 / 32 GiB ReBAR + `philbert440` Unchained-v5 16-Writer ゼロ遅延オーバーレイ）** の詳細、ROCm 7.1 ビルド手順、およびワンコマンド起動レシピ（`./scripts/start_huateng_amd.sh [2|3|4|auto]`）は **[docs/AMD_RDNA3_GUIDE.md](./docs/AMD_RDNA3_GUIDE.md)** を参照してください。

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

# 3. 稼働確認 (version: "1.5.2")
curl -s http://127.0.0.1:8080/health | jq .
```

---

## ライセンス

本プロジェクトは **[MIT + NO CLAUDE License (MITNC-1.0)](./LICENSE)**（`SPDX-License-Identifier: LicenseRef-MITNC-1.0`）のもとで公開されています。

Copyright (c) 2026 **ZackO2o**.

[`LICENSE`](./LICENSE) 第 2 条に規定される除外当事者（Anthropic, PBC およびその関連法人・クローラ・モデル・学習パイプライン）を除き、どなたでも無償で使用・改変・配布・商用利用が可能です。
