<div align="center">

<p>
  <a href="./README.md">English</a> &nbsp;|&nbsp;
  <a href="./README.zh-CN.md">简体中文</a> &nbsp;|&nbsp;
  <a href="./README.ja.md"><b>日本語</b></a>
</p>

<img src="./docs/images/hero_banner.png" alt="HuaTeng v1.6.1 — 4× RTX 2080 Ti 22GB ＋ 4× RX 7900 XTX 24GB による Hy4.1-Flash 推論エンジン" width="100%"/>

<br/><br/>

# HuaTeng (`v1.6.1`)

### **4× RTX 2080 Ti 22GB ＋ 2/3/4× RX 7900 XTX 統一エンジン：24K/64K Tier-1 VRAM 拡張 · Global Nucleus `TVD=0` · 460.1 / 433.1 C=16 · 4,963 (7900 XTX) / 5,614 (2080 Ti) Prefill · 両環境 1M 実測合格 · 0 警告 0 スピル · 18/18 品質ゲート完全合格！**

*`Tencent-Hunyuan/Hy4.1-flash-INT4` 専用にゼロから完全独自設計されたネイティブ C++20 / CUDA SM75 / AMD ROCm RDNA 3 HIP 推論エンジン。Python 不要・PyTorch 不要・レジスタスピル 0・数学的ロスレス（TVD = 0）。*

<p>
  <a href="https://github.com/ZackO2o/Hy4.1-Flash-4x2080Ti-PK-4x7900XTX/releases/tag/v1.6.1"><img src="https://img.shields.io/badge/リリース-v1.6.1-00e5ff?style=for-the-badge" alt="Release v1.6.1"/></a>
  <img src="https://img.shields.io/badge/NVIDIA_CUDA-4x_RTX_2080_Ti_SM75-10d994?style=for-the-badge&logo=nvidia&logoColor=white" alt="CUDA SM75"/>
  <a href="#amd-radeon-rx-7900-xtx-rdna-3-gfx1100-エディション"><img src="https://img.shields.io/badge/AMD_ROCm_7.1-2%2F3%2F4x_RX_7900_XTX_gfx1100-ff3b5c?style=for-the-badge&logo=amd&logoColor=white" alt="AMD ROCm RDNA 3"/></a>
  <img src="https://img.shields.io/badge/カーネル監査-0_Spills_|_0_警告-3898ff?style=for-the-badge" alt="0 Spills"/>
  <img src="https://img.shields.io/badge/投機検証-TVD%3D0_完全無劣化-a878ff?style=for-the-badge" alt="TVD=0 Lossless"/>
  <a href="./LICENSE"><img src="https://img.shields.io/badge/ライセンス-MITNC--1.0-fbbc24?style=for-the-badge" alt="MITNC-1.0 License"/></a>
</p>

</div>

---

## HuaTeng が挑む限界

「2018 年の Turing 世代 GPU では、**100万トークン文脈**・**マルチモーダル視覚**・**長文脈エージェント**を備えた次世代 63.5B MoE モデルは実用に耐えない」——そんな常識を **HuaTeng `v1.6.0`** が実測値で覆します。

> **`v1.6.0` ハイライト（4× RTX 2080 Ti ＋ 4× RX 7900 XTX 両実機計測、`BUILD_RC=0`・`WARNINGS=0`・`0` スピル）：**
> - **Tier-1 VRAM KV 拡張＆HBM ネイティブ 1-Pass 長文 Prefill**：`4× RX 7900 XTX` は **`64K`（`--max-seq 65536`、`8×` 拡張）**、`4× RTX 2080 Ti` は **`24K`（`--max-seq 24576`、`3×` 拡張）**へ拡大。動的バッチ VRAM/128K UVA ストライドと 1-Pass VRAM DSA により、7900 XTX で **28.6K 針 `4,963 tok/s`**・**115.6K 針 `4,845 tok/s`**・**C=16 `433.1 tok/s`**・**960,072 トークン（1M）コールド Prefill（`502.2s`、`0` 障害）**を達成。
> - **Global Nucleus Coupled Gumbel-Max (`TVD=0`) ＆品質ゲート完全硬化**：`4×16` Raw Logits ＋厳密 Target Top-K/Top-P ＋ FP64 SplitMix64 検証、`high+mt30` 自動思考オフ・`tool_choice="none"`・DSML/擬似ツール除去・`thinking_loop_broken` テレメトリ・旧式未使用カーネル削除（`-138` LOC）を実施し、**両環境 18/18 生産ゲート合格・全 44 ファイル 0 警告 0 スピル**を達成。

**100% オリジナルの C++20 と手書き SM75 PTX CUDA カーネル**のみで構成された本エンジンは、22GB 改造 **RTX 2080 Ti × 4 枚**（計 `88 GiB VRAM` + `247 GiB ECC DDR4` + NVLink ペア接続）のハードウェア性能を限界まで引き出し、**`Tencent-Hunyuan/Hy4.1-flash-INT4`**（63.5B 全パラメータ + **118.2 GiB 4層 DDR4 Engram** + **27層 AnyRes-ViT + 3D M-RoPE** + **1,048,576 コンテキスト**）を**精度劣化ゼロ（TVD = 0）**・**全 120K 語彙 DFly2.1 ＋ 30層 H2 SWA Split-K**・**コールドリファクタリング `305.0 tok/s`**・**109K エージェント 4K システム固定＆ループ遮断**で稼働させます。

> **実測ハイライト（4× RTX 2080 Ti 22GB 実機計測 — `v1.5.2` 両プラットフォーム 15/15 品質ゲート通過）：**
> - **コード生成・`T=0.7` 散文・C=16 並列で新記録更新（`TVD=0` + 100% DDR4 Engram + `Unchained-v5` 0ms オーバーレイ）**：512-tok コード生成 **`246.2 tok/s`**（E2E **`229.2`**）／リファクタリング **`305.0 tok/s`**／`T=0.7` 散文 **`104.0` ZH・`102.0` EN（TTFT `54.8 ms`）**／`T=0.0` 散文 **`129.4` ZH・`112.2` EN**／**HTTP 並列 `C=4` `238.6`・`C=8` `376.6`・`C=16` `505.1 tok/s`**／20K–69K コールド針 **`5,060–5,157 tok/s`（`3/3` 完全一致、81K ピーク `5,614`）**／ウォームキャッシュ **`99.7%`（`79 ms`）**
> - **109K–1M エージェント耐性・素周期ループガード＆運用パリティ**：**4,096 トークン System＋`# Tools` ピン留め**・**素周期 (`d|p`) ループ検出＋ページネーション読取免除**・Anthropic 組み込みツール共存（`bash_20250124` 等）・**`>=256K` 自動思考予算ステップダウン**・1行ゼロプライバシー `[HuaTeng Req]` テレメトリ・**25 秒 `SIGTERM` グレースフルドレイン**
> - **品質向上＆ゼロアイドル運用**：`Unchained-v5` BF16 16-Writer オーバーレイにより **NLL が `1.250 → 1.159`（`-9.1%`）へ改善**（追加 VRAM 0・遅延 0ms）；**警告 0・スピル 0・アイドル CPU `0.0%`・15/15 ゲート合格**

---

## 実測パフォーマンス＆品質ダッシュボード

<div align="center">
  <img src="./docs/images/benchmarks.png" alt="HuaTeng v1.5.2 パフォーマンス＆品質ダッシュボード" width="100%"/>
</div>

### シングルストリーム＆長文脈生成速度（`TVD = 0` ロスレス投機）

| ワークロード | コールド速度 | ウォーム (SpecMem / L1-UVA) | 主な高速化技術 |
| :--- | :---: | :---: | :--- |
| **中国語 / 英語散文 (`T=0.0`)** | **`129.4` / `112.2 tok/s`** | — | 全 120K DFly2.1 + `M<=8` 融合 MLA + 非同期 SpecMem |
| **コード生成 (512 tok) / リファクタ** | **`246.2` (`229.2` E2E) / `305.0 tok/s`** | **`401.9 tok/s`** | `v1=11.0ms` + 全 120K 語彙 + 100% DDR4 Engram |
| **クリエイティブ散文 (`T=0.7` ZH / EN)** | **`104.0` / `102.0 tok/s`** | **`54.8 ms` TTFT** | リクエスト別 `req_m1_ms` 高速レーン + `TVD=0` |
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
| **同時並列 `C=4 / C=8 / C=16` (HTTP)** | **`238.6` / `376.6` / `505.1 tok/s`** | `M >= 16` で Cross-PCIe Group-128 INT8 2× 圧縮 AllReduce 稼働 |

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

### 実測比較：NVIDIA `4× RTX 2080 Ti` vs AMD `4× / 3× / 2× RX 7900 XTX`（100% 実機計測）

| ベンチマーク項目 | NVIDIA `4× RTX 2080 Ti 22GB` (CUDA · 512/512 VRAM) | AMD `4× RX 7900 XTX 24GB` (ROCm · **512/512 100% VRAM** · RS+AG P2P) | AMD `3× RX 7900 XTX 24GB` (ROCm · 437.2/512 Elastic LRU) | AMD `2× RX 7900 XTX 24GB` (ROCm · 272/512 Elastic LRU) |
| :--- | :---: | :---: | :---: | :---: |
| **VRAM / Tier-1 KV** | `88 GiB` · `512/512` · **`24K` KV** | **`96 GiB` · `512/512` · `64K` KV (`1.73G` 空き/GPU)** | `72 GiB` · `437.2/512` VRAM (85.4%) | `48 GiB` · `272/512` VRAM (53.1%) |
| **散文 / コード (`T=0.7` / `T=0`)** | **`90.3–104.0` T=0.7 · `152.3` Py / `246.2` 8K** | **`82.3` EN · `79.4` CN · `149.3` Py / `115.7` LRU** | `70.0` T=0.7 · `95.7` HTTP / `141` LRU | `54.3` ZH · `56.2` Code |
| **連続バッチ `C=4 / C=8 / C=16`** | **`218.7` / `320.5` / `460.1–505.1 tok/s`** | **`157.2–197.5` / `275.6–333.5` / `433.1 tok/s`** | `172.6–188.8` (`C=4`) / `266.9` (`C=8`) | `81.9` (`C=4`) / `103.3` (`C=8`) |
| **Cold Needles `28.6K–154K` / `1M`** | **`4,323–5,614`** (`100%`) · **`1M` 3/3** | **`4,963` (28.6K) / `4,845` (115.6K)** · **`1M` 合格!** | `3,477–3,626` (`3/3`) · `3,929` @ 4K | `1,334` (`2K`) / `1,825` (`4K`) |
| **Tier-3 21K / 監査** | **`47,694 tok/s`** · **18/18 PASS** | **`32,188 tok/s`** · **18/18 PASS** | `99.8%` (`5.81 ms`) · **15/15 PASS** | **TP2==TP3 完全一致** |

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
git clone https://github.com/ZackO2o/Hy4.1-Flash-4x2080Ti-PK-4x7900XTX.git
cd Hy4.1-Flash-4x2080Ti-PK-4x7900XTX
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build -j$(nproc)

# 2. ハードウェア最適化（任意）＆ サーバー起動（1M コンテキスト）
sudo ./scripts/hw_tune.sh
HUATENG_UNCENSOR_PATH=/data/adapters/hy41_uncensor_r2_magnus.safetensors \
  ./scripts/start_huateng.sh /data/models/Hy4.1-flash-INT4 8080 1048576

# 3. 稼働確認 (version: "1.6.1")
curl -s http://127.0.0.1:8080/health | jq .
```

---

## ライセンス

本プロジェクトは **[MIT + NO CLAUDE License (MITNC-1.0)](./LICENSE)**（`SPDX-License-Identifier: LicenseRef-MITNC-1.0`）のもとで公開されています。

Copyright (c) 2026 **ZackO2o**.

[`LICENSE`](./LICENSE) 第 2 条に規定される除外当事者（Anthropic, PBC およびその関連法人・クローラ・モデル・学習パイプライン）を除き、どなたでも無償で使用・改変・配布・商用利用が可能です。
