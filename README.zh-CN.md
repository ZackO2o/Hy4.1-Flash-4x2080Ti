<div align="center">

<p>
  <a href="./README.md">English</a> &nbsp;|&nbsp;
  <a href="./README.zh-CN.md"><b>简体中文</b></a> &nbsp;|&nbsp;
  <a href="./README.ja.md">日本語</a>
</p>

<img src="./docs/images/hero_banner.png" alt="HuaTeng v1.7.2 — 4× RTX 2080 Ti PK 4× RX 7900 XTX 双平台满血运行 Hy4.1-Flash" width="100%"/>

<br/><br/>

# HuaTeng (`v1.7.2`)

### **同一引擎 · 规范序对称 PCIe AllReduce（7900 XTX NLL 直降 `-0.0574` · 双机 `spec=T/F` 100% 一致）· 三条底线对齐（`1M` · `Unchained-v5` 锁定 · `TVD=0`）· 7900 XTX `103.7K` 热恢复 / `364.7` C=8 / `443.4` C=16 PK 2080 Ti `96.9K` 热恢复 / `452.0` C=16 / `155.6` PyExec — 双机 18/18 + 13/13 GOLD + 3/3 全绿！**

*100% 原创纯血 C++20 / CUDA SM75 / AMD ROCm RDNA 3 HIP 推理引擎，专为 `Tencent-Hunyuan/Hy4.1-flash-INT4` 从零打造。零 Python、零 PyTorch、零寄存器溢出、无损精度（TVD = 0）、Token 级零标签泄漏。*

<p>
  <a href="https://github.com/ZackO2o/Hy4.1-Flash-4x2080Ti-PK-4x7900XTX/releases/tag/v1.7.2"><img src="https://img.shields.io/badge/正式发行-v1.7.2-00e5ff?style=for-the-badge" alt="Release v1.7.2"/></a>
  <img src="https://img.shields.io/badge/NVIDIA_CUDA-4x_RTX_2080_Ti_SM75-10d994?style=for-the-badge&logo=nvidia&logoColor=white" alt="CUDA SM75"/>
  <a href="#amd-radeon-rx-7900-xtxrdna-3-gfx1100双三四卡专版"><img src="https://img.shields.io/badge/AMD_ROCm_7.1-2%2F3%2F4x_RX_7900_XTX_gfx1100-ff3b5c?style=for-the-badge&logo=amd&logoColor=white" alt="AMD ROCm RDNA 3"/></a>
  <img src="https://img.shields.io/badge/内核审计-0_Spills_|_0_警告-3898ff?style=for-the-badge" alt="0 Spills"/>
  <img src="https://img.shields.io/badge/投机校验-TVD%3D0_数学无损-a878ff?style=for-the-badge" alt="TVD=0 Lossless"/>
  <a href="./LICENSE"><img src="https://img.shields.io/badge/开源协议-MITNC--1.0-fbbc24?style=for-the-badge" alt="MITNC-1.0 License"/></a>
</p>

</div>

---

## 为什么做 HuaTeng？

所有人都说：**2018 年的图灵卡（RTX 2080 Ti）早就跑不动新一代 63.5B MoE + 118 GiB Engram + 100 万上下文 + 原生视觉多模态 + 长程代码 Agent 了。**

**HuaTeng `v1.6.0` 用真实生产数据正面击碎偏见！**

没有一行抄袭、没有一行 Python/PyTorch 胶水层，完全使用 **100% 原创 C++20 + 手写 SM75 PTX CUDA / AMD ROCm RDNA 3 HIP 内核**，将 4 张 22GB 魔改 **RTX 2080 Ti**（`88 GiB` 总显存 + `192–256 GB` ECC DDR4 内存 + 双路 NVLink）与 **2/3/4× AMD RX 7900 XTX 24GB（`96 GiB` 总显存）** 的每一份带宽和算力榨干到物理极限：完整跑通 **`Tencent-Hunyuan/Hy4.1-flash-INT4`**（全量 63.5B 参数 + 118.2 GiB 4 层 DDR4 Engram + 27 层 AnyRes-ViT 视觉 + `Unchained-v5` 精确 BF16 16-Writer 无审查覆盖 + 1,048,576 超长上下文），实现**全局 Nucleus 耦合 Gumbel-Max 无损校验（`TVD = 0`）**、**24K (2080 Ti) / 64K (7900 XTX) 大显存 Tier-1 KV 池**、**双平台 1M 超长上下文冷启实测全通**、**全链路生产质量门禁（`tool_choice="none"`、DSML/伪工具清洗、`high+mt30` 边界、`thinking_loop_broken` 遥测）**，以及 **44/44 全量源码双平台 0 警告 0 溢出编译**！

> **`v1.7.2` 双机质量稳定性彻底治本（规范序对称 PCIe AllReduce 突破 · 双机 `18/18` 全量压测 + `13/13` GOLD 质量 + `3/3` 专项回归 0 失败 · `0` 警告 · `0` 溢出）：**
> - **核心突破 — 规范序对称 PCIe AllReduce（4× 7900 XTX NLL 暴降 `-0.0574` · 零额外 PCIe 流量！）**：彻底查清并根除 `pcie_only_` 路径中 Decode（本卡 `FP32` + 邻卡 `FP16`）与 Prefill（本卡 `FP32` + 邻卡 `G128-INT8`）跨卡归约不对称导致的 `~0.5%` 隐状态偏差——该微小偏差会在 512 专家 Top-16 副本路由器边界触发“跨卡路由分叉（GPU 0 算专家 A、GPU 1 算专家 B 后直接相加）”。改为全部 GPU 按规范卡序 `r = 0..N-1` 对完全一致的量化操作数规约，保证 **100% 跨卡逐比特一致**：`7900 XTX` Echo NLL 从 **`1.935555 → 1.878123`（直降 `-0.0574`**, 优于 `2080 Ti` 的 `1.917260`！），双机 `spec=False == spec=True` 全部 **`True`**，跨平台贪心解码首字差异从 **char `0` 推远至 char `177`**（前 45+ Token 逐字完全一致）！
> - **强制收尾优雅过渡 & `Pelican 4096` 思考预算对齐**：新增 `<=6` Token 强制闭合过渡提示（`"\nFinal answer:\n"` + `</think:opensource>`），命中预捕获 `Verify{6,7}` 零退化且彻底杜绝 CoT 泄漏到正文（`Collatz high` `4096/8192` **4/4 精确 `'871'`**，`fin=stop`）；收紧 `2K..6K` SVG 请求 `medium/high` 思考封顶 `<=320`（`pelican_4096` 三档 **6/6 全通**且 `</svg>` 完整闭合）。
> - **单调防跳步双语复读熔断 & `"tools": []` DSML 空头承诺清除**：将 `(n & 31) == 0` 改为单调步进 `next_soft_loop_n += 24`，彻底免疫投机 `+1..+7` 跳步绕过；新增中英文短语复读守卫并精准豁免 SVG/代码及高数字密度数学推导（`digit_words >= 22%`），`tb2048` 连续 4 轮实测 **`rep5 = 0`**（原 `rep5=76`！）；显式 `"tools": []` 注入无工具约束并在剔除伪工具标签后替换空头承诺（**4/4 DSML 零泄漏全通**）。
> - **双机 `v1.7.2` 满血实测**：`2080 Ti` 再破纪录——`21K` 热恢复 **`96,907 tok/s`（`218.5 ms`）** / **`155.6` PyExec** / **`147.6` LRU** / **`452.0` C=16**；`7900 XTX` 达 **`103,656 tok/s`（`204.3 ms`）** / **`4,835` 96K 针** / **`364.7` C=8** / **`443.4` C=16 Burst**，双机 `18/18 + 13/13 + 3/3` 全绿且 **`faults = 0`**！
> - **延续 `v1.7.1` 核心治本**：`dfly_batch_graphs_` 悬空 UVA 指针根除（`0` CUDA/HIP 700）、并发 PCIe-UVA 槽位限流（`15.4K+4×短并发` 提速 `4.5×`）、`24K–1M` L1-UVA 热缓存自动晋升 Hot-VRAM（`139.9 / 144.7 tok/s`）、`1M` 后异步回温 Engram 与 `101 ms` 错峰零拷贝切换。

> **核心实测数据一览（4× RTX 2080 Ti 22GB `v1.5.2 → v1.6.0` 线上全栈实测）：**
> - **代码、创意散文与高并发全线破纪录（`TVD = 0` + 100% DDR4 常驻 Engram + `Unchained-v5` 0ms 覆盖 + `v1 = 11.0 ms`）**：512-tok 代码生成 **`246.2 tok/s`**（端到端 **`229.2`**）；冷启代码重构 **`305.0 tok/s`**；`T=0.7` 中英创意散文 **`104.0 / 102.0 tok/s`**（流式首字 **`54.8 ms`**）；`T=0.0` 中英散文 **`129.4 / 112.2 tok/s`**；JSON `1..100` 冷 **`304.6`** / 热 **`430.2 tok/s`**；**线上 HTTP `C=4` `238.6` / `C=8` `376.6` / `C=16` `505.1 tok/s`**；**单次发射 Varlen Packed C=16 Prefill 达 `4,587 tok/s`（`16/16` 精确零串话）**
> - **109K–1M 长程 Coding Agent 稳定性与运维双平台齐平**：
>   - **4K System + `# Tools` 协议钉扎 & 满槽 10,560 热显存**：首条 `<｜hy_end:opensource｜>` 扫描扩至 `16,384`，`pin_sys` 升至 **`4,096` tok**；增量轮保持满槽 **`10,476` 槽**（109K 热首字 **`114–122 ms`**、解码 **`123.0 tok/s`**），近期连续滑窗扩至 **`6,144` tok**
>   - **素周期 `d|p` 循环防误杀 + Anthropic 内置工具共存 + `>=256K` 思考预算自动降档**：`p=3..8` 循环检测增加严格素周期（`d|p`）过滤与翻页读取豁免；支持 Anthropic 托管内置工具（`bash_20250124`、`web_search_*`、`text_editor_*`）共存；思考预算环境变量可配（`HUATENG_AUTO_THINK_BUDGET_TOOLS=2048` / `4096`）并在 `>=256K` 长文自动降档（`<=1024` / `<=1536`）；单行零隐私 `[HuaTeng Req]` 结构化观测日志；`25s` `SIGTERM` 优雅排空
> - **20K–1M 纯文本与多模态超长上下文突破**：
>   - **冷启三针（`cached=0`）**：20.3K / 42.6K / 69.4K 实测 **`5,060 / 5,157 / 5,147 tok/s`**（端到端 `4,790–4,951`，**`3/3` 全中**），81K 峰值 **`5,614 tok/s`**；热前缀缓存命中 **`99.7%`**（`3,142/3,151` 仅 **`79 ms`** E2E），82K–100K 热首字 **`102.6 ms`** / 热解码 **`159–170 tok/s`**
>   - **多模态 32K–1M（`generate_multimodal`）**：1-Pass TC DSA 稀疏 Prefill + **NVLink Pair-Leader DSA 双卡广播** + **双缓冲异步 CPU Engram** + **`10,560` 槽 `Hot-VRAM-INT8`** → 30K 多模态 Prefill **`2,951–2,984 tok/s`**、Decode **`66.0–70.7 tok/s`（较 PCIe UVA 提速 `7.1×`）**、精确 RGB 识色 + `3/3` 三针全中
> - **无审查质量跃升与零空转运维门禁**：切换 **`Unchained-v5` BF16 16-Writer 覆盖**后 NLL 困惑度从 **`1.24988 → 1.15934`（直降 `-9.1%`）**，0 额外显存、0 延迟开销；**`BUILD_RC=0`、`0` 警告、`0` 溢出、`0.0%` 空闲 CPU**，`vm.swappiness=0` + `memlock unlimited` + 1 分钟 Watchdog + `logrotate`

---

## 实测性能与质量全景看板

<div align="center">
  <img src="./docs/images/benchmarks.png" alt="HuaTeng v1.7.2 实测性能与质量看板" width="100%"/>
</div>

### `v1.3.2 → v1.5.2` 同硬件线上实测跃升对照表（`huateng.service`）

| 评测维度（线上实测） | `v1.3.2` 基线 | `v1.5.2` 实测 | 提升幅度 | 核心 `v1.5.2` 原创技术 |
| :--- | :---: | :---: | :---: | :--- |
| **英文散文（`T=0.0`，256–512 tok）** | `90.5 tok/s` | **`104.4 – 112.2 tok/s`** | **`+24.0%`** | 全量 120K DFly2.1 + `M<=8` 融合 MLA + 异步 SpecMem |
| **中文散文（`T=0.0`，256–512 tok）** | `85.8 tok/s` | **`110.2 – 129.4 tok/s`** | **`+50.8%`** | 全量 120K 中文词元 + `M<=8` 融合 MLA + 两段式异步 Engram |
| **中英创意写作（`T=0.7`）** | `83.4 tok/s` | **`104.0 / 102.0 tok/s`**（首字 `54.8ms`） | **`+24.7%`** | 单请求 `req_m1_ms` 散文快车道 + Coupled Gumbel-Max（`TVD=0`） |
| **代码生成（`T=0.0`，512 tok）** | `110.8 tok/s` | **`246.2 tok/s`**（端到端 `229.2`） | **`+122.2%`** | `v1=11.0ms` + 全量 120K DFly2.1 + 100% DDR4 Engram + SpecMem |
| **代码重构（`T=0.0`，冷启）** | `136.7 tok/s` | **`305.0 tok/s`**（端到端 `248.5`） | **`+123.1%`** | 全量 120K DFly2.1 + `M<=8` 融合门控 + SpecMem 尾链 |
| **结构化 JSON `1..100`（`T=0.0`）** | `268.2 tok/s` | **`304.6` 冷 / `430.2` 热** | **`+60.4%`** | SpecMem v2 + 预捕获 Lean & `top64` CUDA Graph |
| **109K Coding Agent（5K 系统+工具）** | `pin=64` 丢协议 | **`pin=4,096` · `114ms` / `123 tok/s`** | **钉扎扩 `64×`** | 16K 扫描 + 满槽 `10,476` + `6K` 近期窗 + 素周期 `d\|p` 防误杀 |
| **20K–69K / 81K 冷 Prefill** | `3,726.3 tok/s` | **`5,060–5,157` / `5,614` 峰值**（`3/3`） | **`+50.7%`** | 跨 NUMA Posted-Write AR + 128K 启动 UVA + Eviction-Bloom |
| **热前缀（`3.1K`） / 82K 热首字** | `173.8 ms / 78` | **`79ms`（`99.7%`）/ `102.6ms`（`170`）** | **-55% / 2.2×** | L1-UVA（`2.9ms`）+ 异步 SpecMem + Hot-VRAM-INT8 |
| **多模态 32K（图像 + 29K 文本）** | `9.9 tok/s` 解码 | **`2,984 pf / 68.4–70.7 dec`**（`3/3`） | **解码飙升 `7.1×`** | 1-Pass TC DSA + NVLink 双卡广播 + 异步 Engram + 10K Hot-VRAM-INT8 |
| **16 并发 Packed Prefill（5.8K）** | 串行 `4*B` 发射 | **`4,587 tok/s`（`16/16` 精确）** | **发射数砍 `32×`** | 单次发射 Varlen Packed KV-Store + MLA + `dual_gemm` |
| **线上 HTTP 并发 `C=4 / 8 / 16`** | `304.1`（C=16） | **`238.6` / `376.6` / `505.1 tok/s`** | **`+66.1%`** | Burst-Settle 全显存 + Varlen 单次发射 + 4-Head L1 MLA |
| **NLL 困惑度（`Unchained-v5`）** | `1.24988` NLL | **`1.15934` NLL（`-0.09054`）** | **`-9.1%` NLL** | 精确 BF16 16-Writer 覆盖（0 额外显存、0ms 运行开销） |

### 长上下文延迟跃升、Prefill 与多用户并发

| 评测项 | 实测指标 | 提速倍数与精度细节 |
| :--- | :---: | :--- |
| **130K 提示词 BPE 分词** | **`62.1 ms`**（原 `114.5 s`） | **提速 `1,846×`** · `O(N)` Trie + 零分配整数对 BPE + 官方标点逐位对齐 |
| **100K–121K 前缀 KV 恢复** | **`2.86 – 2.97 ms`**（原 `308.2 ms`） | **提速 `107×`** · L1 常驻无损 FP16 UVA（`18.2 MiB` 30 层 SWA 环快照） |
| **96K–121K 长会话热首字 TTFT** | **`172 – 201 ms`**（原 `70–250 s`） | **提速 `350×+`** · L1-UVA + 增量 Salience + System/Tools 热显存常驻钉扎 |
| **4K / 12.5K / 142.5K UVA Prefill** | **`4,428` / `4,988` / `4,984 tok/s`** | 原生 SM75 W4A8 分块计算 + NVLink 主从 DSA 广播 |
| **26K / 52K / 142K / 211K RULER** | **全档位 `3 / 3` 精确命中** | 增量稀有度保护（Salience Guard）+ Eviction-Bloom 针保护 |
| **1M 同质干草堆三针（`pt=996,158`）** | **`3,892.6 tok/s`** Prefill（`297.6 s`） | **`3 / 3` 全中** · 100% 精确 12-Probe + 18 步二分选优 + NVLink 主从广播 |
| **错峰 C=4（1.5K 提示词，150ms 间隔）** | **`401 ms` TTFT** · **`2,185 ms` 总耗时** | 独立 `sched_thread_` 消除 HTTP 线程劫持（**提速 `7.7×`**） |
| **线上 HTTP 并发 `C=4 / 8 / 16`** | **`238.6` / `376.6` / `505.1 tok/s`** | 单用户 `59.6 / 47.1 / 31.6 tok/s` · `M >= 16` 跨 PCIe 自动触发 Group-128 INT8 2× 压缩 |

### 生产级真实场景 & 用户视角全套验收（`v1.5.2` 实机审计）

| 验收维度 | 覆盖场景 | 实测结论 |
| :--- | :--- | :---: |
| **超长上下文大海捞针（26K–1M）** | 26K、52K、121K、142K、211K、256K（`245K`）与 1M（`996K`）三针跨引用精准检索 | **PASS（全档 3/3 零失误）** |
| **防“雷霆大思考”与 16/16 思考矩阵** | 16/16 参数全兼容（含 `thinking_mode`/`ctk.thinking`/`/v1/responses`）；`pelican high @8K/16K/32K`（`35.9–42.2s`, `rz<=2080`）与 `cat+bike`（`40.4s`）；单请求透出 `reasoning_tokens` & `thinking_forced_closed` | **PASS（14/14 合法 XML，0 循环）** |
| **自主代码 Agent 与工具调用** | 5 轮自主修 Bug Agent（`3.50 s`）、并行多工具（`0.84 s`）、对抗 `<\|调用\|>`/`<\|DSML\|` 源头拦截、严格参数类型、`/v1/responses` 原生工具 | **PASS（0% 标签泄漏）** |
| **视觉多模态与电脑 GUI 操控** | 9/9 视觉 QA + GUI 屏幕点击坐标定位 `(751, 500)`（**0 像素误差**，冷编码 `20.6 ms` / 缓存 `0.15 ms`）+ 图表 OCR | **PASS（0 像素误差）** |
| **代码生成与长结构化 SVG** | `TTLLRUCache` 直通 `python3` 测试；`Pelican SVG` `8K/16K/32K` 及全档位 `100%` 闭合 `</svg>`（0 正文循环误杀） | **PASS（100% 合法）** |
| **工程与运行时稳定性** | `BUILD_RC=0`、`WARNINGS=0`、`SPILL_KERNELS=0`、`0.0%` 空闲 CPU、双平台 **15/15 核心+扩展质量门禁全绿**、`vm.swappiness=0` + `memlock unlimited` + 1 分钟 Watchdog + `logrotate` | **PASS（15/15）** |

---

## 完整硬件配置与拓扑说明（NVIDIA 旗舰 CUDA 路线）

HuaTeng 旗舰 CUDA 路线针对高性价比双路平台 + 4 张魔改 22GB 图灵卡做了软硬件深度协同设计（独立的 **AMD ROCm 7.1 · 2/3/4× RX 7900 XTX** 硬件配置、多卡配方与 2080 Ti 逐项实测对比请见下方专节）：

| 硬件模块 | 实测基准配置 | 在引擎中的核心分工 |
| :--- | :--- | :--- |
| **计算显卡** | **4× NVIDIA GeForce RTX 2080 Ti 22GB**（总计 `88 GiB VRAM`，`SM75`，`280W`） | TP=4 切分 INT4/FP16 权重、30 层 SWA-512 FP16 + 12 层 H2 Split-K Hot-VRAM-INT8 MLA、AnyRes-ViT |
| **卡间互联** | **2 组 NVLink 桥接**（`GPU0⇄GPU1`、`GPU2⇄GPU3` 各 **`51.56 GB/s`**）+ **PCIe Gen3 ×16** | 组内走 **NVLink 无损 FP16 归约**；跨组走 **双通道拆分 AllReduce**（`M>=16` 自动启用 Group-128 INT8 2× 压缩） |
| **主机处理器** | **双路 Intel Xeon Platinum 8222L @ 3.00 GHz**（36 核 72 线程，2 个 NUMA 节点） | NUMA 亲和性绑定、`<2 µs` 主机邮箱同步、L1/Tier-2/3 KV 与 Trie BPE、AVX-512 Engram 检索 |
| **系统内存** | **192 GB（`12×16 GB` 满 12 通道 ECC DDR4-2133）**（亦兼容 256 GB） | 100% 驻留 **118.2 GiB** 4 层 Page-Cache Engram（`0` NVMe 缺页）+ **L1 无损 FP16 UVA** + **1M** Tier-2 UVA KV |
| **高速存储** | **1 TB NVMe SSD**（Lexar） | 快速冷加载与 Page-Cache 映射支撑 |
| **系统与工具链** | **Ubuntu 26.04 LTS**（内核 `7.0.0`）· **驱动 `580.196.11`**（已锁定版本）· **CUDA `12.8.93`** · **GCC `15.2`** | 纯 CMake + Ninja 原生编译，运行时零 Python / 零外部框架依赖 |

---

## 系统架构与 6 阶段运行逻辑详解

<div align="center">
  <img src="./docs/images/architecture.png" alt="HuaTeng v1.7.2 硬件拓扑与 6 阶段运行架构图" width="100%"/>
</div>

一条请求从进入 HTTP 网关到输出最后一个 Token，在 HuaTeng `v1.5.2` 内部按以下 **6 个严密协同的阶段**运转：

1. **阶段 1 — 零拷贝网关、`O(N)` Trie BPE 与 AnyRes-ViT 视觉前端**
   通过单遍零分配 **`TopLevelJsonIndex`** 一次解析 OpenAI（`/v1/chat/completions`、`/v1/responses`）与 Anthropic（`/v1/messages`）请求（消除 ~25 次重复全量扫描）。文本进入扁平 **`O(N)` Trie + 零分配整数对 BPE 分词器**（130K 仅需 **`62.1 ms`，提速 `1,846×`**，且 `://`、`::`、`->`、`":"`、`="` 等复合标点与官方 `tokenizer.json` 100% 逐位一致）。图像走原生 **27 层 AnyRes-ViT + 3D M-RoPE**（冷 `20.6 ms` / SHA-256 命中 **`0.15 ms`**，GUI 点击 **0 像素误差**）。对外 API 默认锁定单一无审查模型 `Hy4.1-flash-INT4`（Rank-2 增量 `3.94 MiB/GPU`）。

2. **阶段 2 — 独立常驻连续批处理调度器（`sched_thread_`）**
   将调度循环彻底剥离出 HTTP 请求线程，根治“先到请求被慢请求拖死”的问题：**短请求完成即刻返回**（错峰 C=4 墙钟耗时从 `16.9 s` 直降至 `2.18 s`），配合**动态 Prefill 切片**、**短请求打包抢占**、**单步 TP4 交错节拍器（`dec_steps = 1`）** 以及**独立 GPU 停滞看门狗**（0 故障）。

3. **阶段 3 — W4A8 混合 Prefill 与 4 级 1M 上下文 KV 引擎**
   Prefill 阶段调用原生 SM75 W4A8 矩阵内核（峰值 `4,988 tok/s`），KV 缓存跨越四层存储无缝协同：
   - **L1 常驻无损 FP16 UVA（`18.2 MiB`）**：锁页保存 30 层 SWA 环精确 FP16 快照，100K–121K 多轮续聊恢复仅需 **`2.86 ms`（提速 `107×`）** 且无多轮 INT8 反复量化漂移，让 **96K–121K 热会话 TTFT 稳定在 `172–201 ms`**；
   - **Tier-1 显存热层**：30 层 SWA-512 保持精确 FP16，12 层 DSA-MLA 启用 **`10,560` 槽 `Hot-VRAM-INT8`** 直读，支持 **System + `# Tools` 前缀显存钉扎（最高 `4,096` Token）** 与最高 **`6,144` Token 近期连续滑窗**，确保 100K+ Coding Agent 协议与近期命令永不丢失；
   - **Tier-2 NUMA 锁页 UVA 池**：最高支撑 **1,048,576 Token**，由 **12/12 DSA 稀疏索引器**（精确 12-Probe + 18 步二分阈值 + NVLink 主从广播）按需拉取 Top-K；
   - **Tier-3 增量前缀缓存 + Eviction-Bloom**：采用**增量 CPU Salience 与增量 UVA 保存**，彻底消除长会话重复全量扫描，同时保障 26K–1M 三针检索 **3/3 全中**。

4. **阶段 4 — 原生 SM75 TP4 计算核心与 H2 Split-K FlashMLA**
   4 张 2080 Ti 并行推进全部 **42 层网络**（12 层 DSA-MLA + 30 层 SWA-512，128 路由专家选 16 + 1 共享专家），所有算子全部通过 `ptxas` **0 寄存器溢出**审计。长上下文注意力引入 **1-Warp-Per-Row H2-Shared Split-K（`S=4`）热显存 FlashMLA 内核**（`105` 寄存器、`0` 溢出、短上下文自动零开销直通），将 121K 热显存 `draft` 削减 **`-49.5%`**（`5.48 ms → 2.77 ms`）、`verify` 削减 **`-21%`**（`29.19 ms → 23.05 ms`）。**118.2 GiB 4 层 DDR4 Engram** 在起草窗口内异步预计算（零阻塞）。AllReduce 在 NVLink 组内保持精确 FP16（`51.56 GB/s`），跨 PCIe 组间在 `M < 16` 走 `<2 µs` 主机邮箱，在 `M >= 16` 自动启用 **Group-128 INT8 2× 带宽压缩**。

5. **阶段 5 — DFly2.1 无损投机树与预捕获 CUDA Graph**
   融合 **DFly2.1 + LC-Head + ConfHead + SpecMem** 构建多分支候选树，并结合**高熵平直 `M=1` 边际旁路**避免低命中散文浪费草稿开销。验证前运行 **单 CTA Top-32 Per-Row Cert-INT8 LM-Head 重排内核**（`12 µs`、`63` 寄存器、`0` 溢出），目标校验采用 **耦合 Gumbel-Max（`TVD = 0`）** 数学无损验证。常用 Decode/Verify 及 `top64` 形状在启动阶段一次性完成 CUDA Graph 预捕获。

6. **阶段 6 — 防“雷霆大思考”熔断、4 路工具漂移救援与零泄漏状态机**
   全链路守住生产质量底线：
   - **L1 栈哈希 3/4-Gram 思考句干循环熔断器**（`5 KB` L1 哈希表、单次 `~0.8 µs`，免疫多 Token 投机步进跳跃）：秒级捕获“自我怀疑/模板句干复读”循环（`4-gram >= 10×` / `3-gram >= 16×`），平滑闭合 `</think>` 并完整吐出最终答案（`Collatz 996` 思考从 `23.31 s` 降至 **`5.04 s`**）；
   - **4 档独立 `reasoning_effort` 预算**：`none/off`（`0`）、`low`（`512`）、`medium`（`1280`）、`high`（自适应 `<= 2048`）、`xhigh`（`8192`），配合 32 Token 句界软收尾；
   - **Schema 感知严格参数类型化 + 4 路工具漂移救援**：自动抢救 `<|调用|>`、混合全角/半角 `<｜DSML｜>`、`<tool_call>` 漂移并完好保留 Windows 反斜杠路径，严格校验参数 JSON 类型并清理 `</think>` 边界，实现 **0% 工具标签泄漏**。

> 更深入的内核设计与显存排布请参阅 [docs/ARCHITECTURE.md](./docs/ARCHITECTURE.md)。

---

## AMD Radeon RX 7900 XTX（RDNA 3 `gfx1100`）双/三/四卡专版

> **同一套纯血 C++20 引擎 · 双平台逐字节对齐 · CUDA 路线零回归**：HuaTeng 完整兼容 **AMD ROCm 7.1（`-DHUATENG_USE_HIP=ON -DAMDGPU_TARGETS=gfx1100`）**，原生集成 **RDNA 3 硬件 WMMA（含 DSA 稀疏索引器！）+ 0-LDS DPP 归约**、**通用 2 / 3 / 4 卡张量并行**、**100% 无损 41 层全局弹性专家级 LRU Hot-VRAM 缓存（3× 7900 XTX 达 `437.2/512 = 85.4%` 显存，`0-D2H` 瞬时归还）**、**4-Block WC 最优 `uint4` Posted-Write P2P Prefill AllReduce + 3 阶段硬件 SDMA 冷专家预取** 与 **全卡 `350W` + `COMPUTE` 调优**。与旗舰 `4× RTX 2080 Ti` 明确区分硬件与数据，双机均通过 **15/15 线上质量门禁**，零水分！

<div align="center">
  <img src="./docs/images/amd_vs_nvidia_benchmarks.png" alt="HuaTeng 双平台实测对比：AMD RX 7900 XTX vs NVIDIA RTX 2080 Ti" width="100%"/>
</div>

### 实机逐项硬核对比：NVIDIA `4× RTX 2080 Ti` vs AMD `4× / 3× / 2× RX 7900 XTX`（100% 实机实测，零估算！）

| 评测维度（同套 `Hy4.1-flash-INT4` + `Unchained-v5`） | NVIDIA `4× RTX 2080 Ti 22GB`（CUDA SM75 · 512/512 · NVLink2） | AMD `4× RX 7900 XTX 24GB`（ROCm 7.1 · **512/512 全显存** · RS+AG P2P） | AMD `3× RX 7900 XTX 24GB`（ROCm 7.1 · **437.2/512 弹性 LRU**） | AMD `2× RX 7900 XTX 24GB`（ROCm 7.1 · **272/512 弹性 LRU**） |
| :--- | :---: | :---: | :---: | :---: |
| **总显存与 Tier-1 KV 池** | `88 GiB` · `512/512` · **`24K` Tier-1 KV** | **`96 GiB` · `512/512` · `64K` Tier-1 KV（每卡余 `1.73G`）** | `72 GiB` · `437.2/512` 弹性显存（85.4%） | `48 GiB` · `272/512` 弹性显存（53.1%） |
| **Verify 屋顶延迟 (`v1 / v4 / v7`)** | **`11.0 / 15.2 / 20.0 ms`** | **`14.4 / 18.0 / 21.4 ms`**（RS+AG 直砍 `-10ms`！） | `13.9 / 23.2 / 32.6 ms` | `48.9–50.6 tok/s` 基线 `M=1` |
| **创意散文 (`T=0.7` v1.7.2)** | **`89.0` EN · `90.0` CN**（峰值 `104.0`） | **`80.5` EN · `80.5` CN**（NLL 直降 `-0.0574`！） | `87.8` ZH · `70.0` `T=0.7` 流式（`94ms`） | `54.3` ZH / `54.0` EN（`T=0.0`） |
| **投机代码生成 (`T=0.0` v1.7.2)** | **`155.6` Py / `147.6` LRU（`246.2` 8K）** | **`139.1` Py / `117.5` LRU（峰值 `194.9`）** | `95.7` HTTP / `102.4` Suite / `141.0` LRU | `55.2–56.2 tok/s` |
| **错峰并发插队 / Batch 尾流** | **`101–111 ms` 插队 · `137.3` 尾流（`2.1×`）** | **`101–120 ms` 插队 · `123.0` 尾流（`2.0×`）** | 零拷贝 Slot-0 切换 | 零拷贝 Slot-0 切换 |
| **独立并发 `Unique C=4 / 8 / 16`** | **`222.9` / `321.5` / `452.0`（峰值 `480.0`）** | **`221.7` / `364.7` / `417.5`（突发 `443.4`）** | `172.6–188.8`（`C=4`）/ `266.9`（`C=8`） | `81.9`（`C=4`）/ `103.3`（`C=8`） |
| **持续混合 `3×C=8` / 共享 `C=4`** | **`283.5 tok/s`** · `865.8 ms`（`4/4`） | **`289.2 tok/s`** · **`782.3 ms`（`4/4`）** | — | — |
| **冷启三针 (`28.6K / 115.6K / 1M`)** | **`4,284` / `4,530`** · **`1M` 3/3 全中** | **`4,840`（21K）/ `4,835`（115K）** · **`1M` 通关！** | `3,477–3,626`（`3/3`）· `3,929` @ 4K | `1,334`（`2K`）/ `1,825`（`4K`） |
| **Tier-3 21K 热恢复 / 24K L1 热解码** | **`96,907 tok/s`**（`218.5ms` 新高！）· **`139.9`** | **`103,656 tok/s`**（`204.3ms`！）· **`144.7`** | `99.8%` Tier-3（`5.81 ms`）· `25,710` @ 4K | `4,754`（`2K`）/ `8,922`（`4K`） |
| **Echo NLL 与 `v1.7.2` 全栈审计** | **`1.917` NLL · 18/18 + 13/13 + 3/3 PASS** | **`1.878` NLL（`spec=T/F`）· 18/18 + 13/13 + 3/3** | **15/15 PASS** · `0` 警告 · `0` 溢出 | **NextTok `45813`/`54403` 逐位一致** |

### AMD RDNA 3 专属硬件拓扑与 2 / 3 / 4 卡配方总览

<div align="center">
  <img src="./docs/images/amd_rdna3_architecture.png" alt="HuaTeng AMD RDNA 3 硬件拓扑与 2/3/4 卡动态 MoE 专家级 LRU 配方" width="100%"/>
</div>

| 硬件模块 | AMD RDNA 3 实测平台配置（与 2080 Ti 服务器完全区分） | 在引擎中的关键角色 |
| :--- | :--- | :--- |
| **计算显卡** | **4× AMD Radeon RX 7900 XTX 24GB**（总计 `96 GiB VRAM`，`gfx1100`，单卡 `960 GB/s` GDDR6；通用 2/3/4 卡配方） | 原生 Wave32 + 硬件 WMMA + 49 处 `ht_lds_sync()` + **`64K` Tier-1 显存 KV**（每卡余 `1.73 GiB`，0 溢出） |
| **PCIe 互联** | **4 条独立 EPYC PCIe 4.0 x16 根复合体**（`16 GT/s`、**32 GiB Resizable BAR**、**全 4 卡解锁 `350.0W`** + `COMPUTE` + 禁用 RunPM） | 2-Stage RS+AG P2P AR（Decode B=8 `1.89 ms`，Prefill `24.8 GB/s/卡`，0 DDR4）+ HBM 原生单遍 `8K–64K` DSA |
| **CPU 与内存** | **单路 AMD EPYC 7K62**（48 核 96 线程，单 NUMA 0，`AVX2+FMA`）· **256 GB（可用 `247 GiB`）8 通道 ECC DDR4-2133** | `118.2 GiB` Engram **100% 驻留 DDR4 Page Cache** + 轻量溢出区（TP=3 仅 `4.74 GiB/卡`）+ 1M UVA KV |
| **无审查覆盖包** | **[`philbert440/Hy4.1-flash-Unchained-v5`](https://huggingface.co/philbert440/Hy4.1-flash-Unchained-v5)**（`792 MiB`，`L10..L41` 精确 16 路 BF16 Writers） | 加载期直接原地融合进稠密 FP16 权重，**0 额外显存、0 运行时延迟损耗** |
| **系统与一键脚本** | **Ubuntu 24.04 LTS** · **ROCm `7.1.0`**（`hipcc`）· **CMake + Ninja** | 开箱即用 [`scripts/hw_tune_amd.sh`](./scripts/hw_tune_amd.sh) + [`scripts/start_huateng_amd.sh`](./scripts/start_huateng_amd.sh) |

```bash
# 1. AMD ROCm 7.1 (RDNA 3 gfx1100) 原生一键编译
cmake -S . -B build_hip -G Ninja -DCMAKE_BUILD_TYPE=Release -DHUATENG_USE_HIP=ON -DAMDGPU_TARGETS=gfx1100
cmake --build build_hip -j$(nproc)

# 2. 全卡解锁 350W + COMPUTE 档 + DPM=high，并按卡数一键启停不同配方（Tier-1 8192 显存 KV，Tier-2 UVA 自动扩至 1M）：
sudo ./scripts/hw_tune_amd.sh
./scripts/start_huateng_amd.sh 3 /models/Hy4.1-flash-INT4 8080   # 配方 B：3× RX 7900 XTX（437.2/512 弹性专家 LRU）
./scripts/start_huateng_amd.sh 2 /models/Hy4.1-flash-INT4 8080   # 配方 A：2× RX 7900 XTX（272/512 弹性专家 LRU）
./scripts/start_huateng_amd.sh 4 /models/Hy4.1-flash-INT4 8080   # 配方 C：4× RX 7900 XTX（512/512 全显存）
```

> 完整的 AMD RDNA 3 硬件压测微基准、非 2 次幂 TP=3 设计与 2/3/4 卡部署专篇请参见 **[docs/AMD_RDNA3_GUIDE.md](./docs/AMD_RDNA3_GUIDE.md)**。

---

## 快速开始

### 1. 环境准备与模型下载
- **硬件**：4× RTX 2080 Ti 22GB（总显存 ≥ 88 GiB），主机内存 ≥ 160 GiB（推荐 256 GiB 以承载 118.2 GiB DDR4 Engram + 1M UVA KV）
- **软件**：Linux、CUDA `>= 12.4`（已于 `12.8` 实测通过）、CMake `>= 3.24`、Ninja、GCC `>= 11`

| 模型 / 增量包 | 下载地址 | 体积 | 说明 |
| :--- | :--- | :---: | :--- |
| **官方基础权重（INT4，必选）** | [Hugging Face (`tencent/Hy4.1-flash-INT4`)](https://huggingface.co/tencent/Hy4.1-flash-INT4) · [魔搭 ModelScope（国内高速）](https://modelscope.cn/models/Tencent-Hunyuan/Hy4.1-flash-INT4) | ~201 GB（132 分片） | 完整 63.5B MoE + 63.5B Engram + AnyRes-ViT + DFly2.1 |
| **官方满精度参考（BF16）** | [Hugging Face (`tencent/Hy4.1-flash`)](https://huggingface.co/tencent/Hy4.1-flash) · [ModelScope](https://modelscope.cn/models/Tencent-Hunyuan/Hy4.1-flash) | 全量 BF16 | 上游原版 BF16 权重 |
| **无审查 INT4 权重（直替换 / 增量源，推荐）** | [Hugging Face (`0xMagnus/Hy4.1-flash-INT4-UNCENSORED`)](https://huggingface.co/0xMagnus/Hy4.1-flash-INT4-UNCENSORED) | INT4 直替换 | 仅对稠密输出投影做正交手术，路由专家/Engram/ViT/DFly2.1 与官方逐字节一致 |
| **去审查 BF16 源权重** | [Hugging Face (`mazinb/Hy4.1-flash-Abliterated`)](https://huggingface.co/mazinb/Hy4.1-flash-Abliterated) | 全量 BF16 | Rank-2 正交定向去拒答（Lucid） |

```bash
# 方式 A：魔搭 ModelScope（国内推荐）
modelscope download --model Tencent-Hunyuan/Hy4.1-flash-INT4 --local_dir /data/models/Hy4.1-flash-INT4

# 方式 B：Hugging Face CLI
hf download tencent/Hy4.1-flash-INT4 --local_dir /data/models/Hy4.1-flash-INT4
```

### 2. 一键编译（0 警告 · 0 溢出）
```bash
git clone https://github.com/ZackO2o/Hy4.1-Flash-4x2080Ti-PK-4x7900XTX.git
cd Hy4.1-Flash-4x2080Ti-PK-4x7900XTX

cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build -j$(nproc)
```

### 3. 系统调优与启动服务
```bash
# 可选：开启显卡持久模式、280W 功耗墙、CPU 性能调度与透明大页
sudo ./scripts/hw_tune.sh

# 启动多协议生产推理服务（24K Tier-1 显存 KV + Tier-2 UVA 自动扩至 1M，自动加载 Unchained-v5 无审查覆盖并锁定）
./scripts/start_huateng.sh /data/models/Hy4.1-flash-INT4 8080 24576
```

### 4. 单一默认无审查模型策略与 Rank-2 增量包格式
在生产服务模式（`--serve`）下，HuaTeng 对外**仅开放唯一默认无审查模型 `Hy4.1-flash-INT4`**：
- 启动时加载 **`3.94 MiB/GPU`** 的 `safetensors` Rank-2 投影包（`--uncensor-pack` 显式指定，或自动探测 `/data/adapters/hy41_uncensor_r2_magnus.safetensors` / `hy41_uncensor_r2.safetensors`）以及可选 **`0.76 MiB`** DFly2.1 起草端对齐包（`HUATENG_DFLY_UNC_PACK`），预折叠进 NVLink AllReduce + FFN 内核，**零额外解码延迟**。
- `GET /v1/models` 仅返回 `Hy4.1-flash-INT4`；`GET /v1/uncensor` 返回 `{"loaded":true,"enabled":true,"locked":true,...}`；`POST /v1/uncensor` 固定返回 `403 Forbidden`，对外禁止 `+base` / `uncensored=false` 切换。如运维需启动官方原版基座，可在启动命令附加 `--uncensor-off`。

| 文件类型 | 必需 Tensor（`safetensors`） | 数据类型与精确维度 | 配置要点 |
| :--- | :--- | :--- | :--- |
| **主模型 Rank-2 增量包（`3.94 MiB`）** | `u_attn`, `v_attn`, `u_ffn`, `v_ffn`, `scales` | `F32 [42, 2, 3072]` ×4 + `F32 [42, 3]` | `scales[l] = [attn, shared_ffn, routed_ffn]`；默认生效 `L05–L41`（`[1, 1, 0]`，74 writers），预折叠零延迟 |
| **可选 DFly2.1 起草对齐包（`0.76 MiB`）** | `dfly_unc_A`, `dfly_unc_B`, `dfly_unc_bias`（可选） | `F16/BF16 [R, 3072]`, `[3072, R]`, `[3072]`（`1 ≤ R ≤ 64`） | 仅作用于投机起草端（目标校验 `TVD = 0` 无损） |

- 完整字节布局、投影公式与 Python 构建脚本详见 **[docs/UNCENSOR_FORMAT.md](./docs/UNCENSOR_FORMAT.md)**。

### 5. 健康检查与 API 调用
```bash
# 1. 健康检查（返回 version: "1.7.2"、缓存命中与看门狗全量遥测）
curl -s http://127.0.0.1:8080/health | jq .

# 2. 查看模型列表（仅开放单一默认无审查模型 Hy4.1-flash-INT4）
curl -s http://127.0.0.1:8080/v1/models | jq .

# 3. OpenAI 兼容对话接口（支持流式、视觉、工具调用、4 档思考模式与 JSON Schema）
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Hy4.1-flash-INT4",
    "reasoning_effort": "medium",
    "messages": [{"role": "user", "content": "请用 C++20 写一个无锁 SPSC 环形队列。"}],
    "temperature": 0.7,
    "max_tokens": 2048
  }'
```

开箱即用的接口列表：
- `POST /v1/chat/completions` — OpenAI Chat Completions（SSE 流式、视觉多模态、工具调用、JSON FSM、4 档 Thinking）
- `POST /v1/responses` — OpenAI Responses API
- `POST /v1/messages` — Anthropic Messages API
- `GET /v1/models` & `GET /v1/uncensor` — 单一默认无审查模型及锁定状态查询（`POST /v1/uncensor` 返回 `403`）
- `POST /v1/adapters/lora/load` & `/v1/adapters/steering/load` — LoRA 与 Steering 向量热插拔
- `GET /health` & `GET /metrics` — 实时吞吐、缓存命中率、循环熔断与看门狗监控指标

---

## 开源协议

本项目采用 **[MIT + NO CLAUDE License (MITNC-1.0)](./LICENSE)**（`SPDX-License-Identifier: LicenseRef-MITNC-1.0`）。

Copyright (c) 2026 **ZackO2o**.

除 [`LICENSE`](./LICENSE) 第 2 条明确列出的被排除方（Anthropic, PBC 及其关联方、爬虫、模型与训练管线）外，任何人或组织均可免费使用、复制、修改、合并、发布、分发、再许可及销售本作品。
