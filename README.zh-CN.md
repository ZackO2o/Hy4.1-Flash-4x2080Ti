<div align="center">

<p>
  <a href="./README.md">English</a> &nbsp;|&nbsp;
  <a href="./README.zh-CN.md"><b>简体中文</b></a> &nbsp;|&nbsp;
  <a href="./README.ja.md">日本語</a>
</p>

<img src="./docs/images/hero_banner.png" alt="HuaTeng v1.5.1 — 4× RTX 2080 Ti 22GB 满血运行 Hy4.1-Flash" width="100%"/>

<br/><br/>

# HuaTeng (`v1.5.1`)

### **4 张 2018 年魔改 2080 Ti 22GB，硬刚 63.5B 满血多模态 MoE + 1M 上下文 + 中英冷启散文破 105 tok/s + 169.3 代码生成 + 305.0 代码重构 + 469.8 C=16 突发！**

*100% 原创纯血 C++20 / CUDA SM75 推理引擎，专为 `Tencent-Hunyuan/Hy4.1-flash-INT4` 从零打造。零 Python、零 PyTorch、零寄存器溢出、无损精度（TVD = 0）、Token 级零标签泄漏。*

<p>
  <a href="https://github.com/ZackO2o/Hy4.1-Flash-4x2080Ti/releases/tag/v1.5.1"><img src="https://img.shields.io/badge/正式发行-v1.5.1-00e5ff?style=for-the-badge" alt="Release v1.5.1"/></a>
  <img src="https://img.shields.io/badge/CUDA-SM75_图灵架构-10d994?style=for-the-badge&logo=nvidia&logoColor=white" alt="CUDA SM75"/>
  <img src="https://img.shields.io/badge/内核审计-0_Spills_|_0_警告-3898ff?style=for-the-badge" alt="0 Spills"/>
  <img src="https://img.shields.io/badge/投机校验-TVD%3D0_数学无损-a878ff?style=for-the-badge" alt="TVD=0 Lossless"/>
  <a href="./LICENSE"><img src="https://img.shields.io/badge/开源协议-MITNC--1.0-fbbc24?style=for-the-badge" alt="MITNC-1.0 License"/></a>
</p>

</div>

---

## 为什么做 HuaTeng？

所有人都说：**2018 年的图灵卡（RTX 2080 Ti）早就跑不动新一代 63.5B MoE + 118 GiB Engram + 100 万上下文 + 原生视觉多模态 + 长程代码 Agent 了。**

**HuaTeng `v1.5.1` 用真实生产数据正面击碎偏见！**

没有一行抄袭、没有一行 Python/PyTorch 胶水层，完全使用 **100% 原创 C++20 + 手写 SM75 PTX CUDA 内核**（本版同时深度去冗余，净精简 **`-3,268` 行** 历史代码），将 4 张 22GB 魔改 **RTX 2080 Ti**（`88 GiB` 总显存 + `247 GiB` ECC DDR4 内存 + 双路 NVLink）的每一份带宽和算力榨干到物理极限：完整跑通 **`Tencent-Hunyuan/Hy4.1-flash-INT4`**（全量 63.5B 参数 + 118.2 GiB 4 层 DDR4 Engram + 27 层 AnyRes-ViT 视觉 + 1,048,576 超长上下文），实现**零降智（TVD = 0 数学无损）**、**中英文冷启散文双双突破 `104.6–105.5 tok/s`**、**冷启代码生成 `169.3 tok/s` / 重构 `305.0 tok/s`**、**C=16 突发 `469.8 tok/s`** 以及 **W83 防过思考/防 SVG 误杀/零标签泄漏全线治本通关**！

> **核心实测数据一览（4× RTX 2080 Ti 22GB `v1.5.1` 线上服务实测，零水分）：**
> - **中英散文双破 100++ tok/s & 代码/并发全线新高（全量 120K DFly2.1 + `M<=8` 融合 MLA Step-3 + 30 层 H2 SWA Split-K）**：英文冷启散文 **`104.6 tok/s`**（HTTP 端到端 `101.9 tok/s`，512 tok）；中文冷启散文 **`105.5 tok/s`**（HTTP 端到端 `104.1 tok/s`，512 tok）；创意写作 `T=0.7` **`90.9 tok/s`**；C++20 代码生成 **`169.3 tok/s`**（端到端 `166.0 tok/s`）；冷启代码重构 **`305.0 tok/s`**（端到端 `248.5 tok/s`）；JSON `1..100` 冷 **`304.6`** / 热 **`430.2 tok/s`**；**C=16 突发首破 `469.8 tok/s`（`29.4 tok/s`/用户）**；4K Prefill 冷 **`5,070.9`** / 热 SWA-Bridge **`55,805.7 tok/s`**；单卡保持 **`685–727 MiB`** 空闲显存余量
> - **W83 过思考、SVG 误杀与中断协议全线治本修复（`v1.5.1`）**：
>   - **变化载荷结构化模板豁免**：零堆分配栈上校验，精准识别带变化坐标的 `<line x1="230" y1="360" x2=.../>` 车轮辐条与 JSON/HTML 表格，**`D_suffix`（带 `end with </svg>.`）从 W83 的 `0/2` 提升至 `2/2` 合法闭合 XML**（`9,347–9,956` 字，`0` 误杀），同时保留对卡死复读的精准拦截
>   - **思考态多词短语复读守卫**：不再因 SVG 坐标含数字占比 ≥22% 而失效，**`B_mtt4096` 思考从 `2,854` 提前至 `1,993 tok`（`-861 tok`）、耗时 `50.50s → 39.66s`（快 `10.8s`）**且完整闭合 XML，对算术推导链零误伤
>   - **标准循环中断协议**：正文触发 `hit_loop` 统一返回 OpenAI 标准 **`finish_reason="length"`**（`/v1/messages` 返回 `max_tokens`，`/v1/responses` 返回 `incomplete`）+ **`huateng_metrics.loop_broken=true`**，杜绝 LiteLLM 等上游网关将其静默归一化成 `"stop"`
>   - **数值精度与工具漂移加固**：`M<=5 → M<=8` 融合 MLA 消除 1-ULP 边界差异、关闭有损 `M=16` INT8 AR、修复贪心精确缓存命中、16 目标 `prev6` Token 级 DSML/工具漂移拦截（`pwsh` 流式 **0 泄漏**）、冷热态 `flumoxadine` **2/2 干净无编造**、`pulitzer_high`（Brandon Som / *Tripas*）与 `Solaris`（Stanisław Lem）全绿
> - **100K–1M 长上下文、多模态视觉与零缺陷交付**：100K 冷 Prefill **`5,065 tok/s`**、100K 热首字 **`130.5 ms`**、256K & 1M RULER **全档 3/3 全中**、27 层 AnyRes-ViT **0 像素 GUI 点击定位**；全库净精简 **`-3,268` 行**，**`BUILD_RC=0`、`0` 警告、`0` 寄存器溢出、`0` 看门狗故障**

---

## 实测性能与质量全景看板

<div align="center">
  <img src="./docs/images/benchmarks.png" alt="HuaTeng v1.5.0 实测性能与质量看板" width="100%"/>
</div>

### `v1.3.2 → v1.5.1` 同硬件线上实测跃升对照表（`huateng.service`）

| 评测维度（线上实测） | `v1.3.2` 基线 | `v1.5.1` 实测 | 提升幅度 | 核心 `v1.5.1` 原创技术 |
| :--- | :---: | :---: | :---: | :--- |
| **英文散文（`T=0.0`，512 tok）** | `90.5 tok/s` | **`104.6 tok/s`**（端到端 `101.9`） | **`+15.6%`** | 全量 120K DFly2.1 + `M<=8` 融合 MLA Step-3 + H2 SWA Split-K |
| **中文散文（`T=0.0`，512 tok）** | `85.8 tok/s` | **`105.5 tok/s`**（端到端 `104.1`） | **`+23.0%`** | 全量 120K 中文词元 + `M<=8` 融合 MLA + 两段式异步 Engram |
| **英文创意写作（`T=0.7`）** | `83.4 tok/s` | **`90.9 tok/s`**（端到端 `89.0`） | **`+9.0%`** | 因果 `M_stage1=1` 极简草稿 + Coupled Gumbel-Max（`TVD=0`） |
| **代码生成（`T=0.0`，512 tok）** | `110.8 tok/s` | **`169.3 tok/s`**（端到端 `166.0`） | **`+52.8%`** | 全量 120K 词表 + `M<=8` 融合 MLA + SpecMem v2 |
| **代码重构（`T=0.0`，冷启）** | `136.7 tok/s` | **`305.0 tok/s`**（端到端 `248.5`） | **`+123.1%`** | 全量 120K DFly2.1 + `M<=8` 融合门控 + SpecMem 尾链 |
| **结构化 JSON `1..100`（`T=0.0`）** | `268.2 tok/s` | **`304.6` 冷 / `430.2` 热** | **`+60.4%`** | SpecMem v2 + 预捕获 Lean & `top64` CUDA Graph |
| **4K Prefill 冷 / 热 SWA-Bridge** | `4,428 tok/s` | **`5,070.9` / `55,805.7 tok/s`** | **热启 `11×`** | SM75 W4A8 分块 Prefill + L1 SWA-Bridge 前缀缓存 |
| **100K 冷 Prefill（81K 词元）** | `3,726.3 tok/s` | **`4,999 – 5,065 tok/s`** | **`+35.9%`** | 跨 NUMA Posted-Write AllReduce + 128K 启动 UVA + 延迟 T3 |
| **100K 热轮次首字 TTFT** | `173.8 ms` | **`128.5 – 161.5 ms`**（60K: `127ms`） | **`-26.1%`** | L1-UVA（`2.9ms`）+ 增量 SpecMem + 首字零阻塞发射 |
| **并发突发（C=8 / C=16）** | `304.1`（C=16） | **`331.9`（C=8） / `469.8`（C=16）** | **`+54.5%`** | Burst-Settle 全显存分区 + 4-Head L1 MLA + CSR-NoAtomic |
| **`D_suffix` SVG（`end with </svg>.`）** | `0/2`（W83） | **`2/2` 合法闭合 XML**（`43.5–46.5s`） | **彻底修复** | 零堆分配变化载荷结构化模板豁免（`0` 误杀） |
| **`B_mtt4096`（`max_thinking=4096`）** | `50.5s / 2,854 rtok` | **`39.66s / 1,993 rtok`**（合法 XML） | **`-861 rtok`** | 思考态多词短语复读守卫（对算术链零误伤） |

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
| **8 并发突发（C=8）** | **`355.8 tok/s`** 聚合 | 单用户约 **`44.5 tok/s`** |
| **16 并发突发（C=16）** | **`432.0 tok/s`** 聚合 | 单用户约 **`27.0 tok/s`** · `M >= 16` 跨 PCIe 自动触发 Group-128 INT8 2× 压缩 |

### 生产级真实场景 & 用户视角全套验收（`v1.5.0` 实机审计）

| 验收维度 | 覆盖场景 | 实测结论 |
| :--- | :--- | :---: |
| **超长上下文大海捞针（26K–1M）** | 26K、52K、121K、142K、211K、256K（`245K`）与 1M（`996K`）三针跨引用精准检索 | **PASS（全档 3/3 零失误）** |
| **防“雷霆大思考”与 16/16 思考矩阵** | 16/16 参数全兼容（含 `thinking_mode`/`ctk.thinking`/`/v1/responses`）；`pelican high @8K/16K/32K`（`35.9–42.2s`, `rz<=2080`）与 `cat+bike`（`40.4s`）；单请求透出 `reasoning_tokens` & `thinking_forced_closed` | **PASS（14/14 合法 XML，0 循环）** |
| **自主代码 Agent 与工具调用** | 5 轮自主修 Bug Agent（`3.50 s`）、并行多工具（`0.84 s`）、对抗 `<\|调用\|>`/`<\|DSML\|` 源头拦截、严格参数类型、`/v1/responses` 原生工具 | **PASS（0% 标签泄漏）** |
| **视觉多模态与电脑 GUI 操控** | 9/9 视觉 QA + GUI 屏幕点击坐标定位 `(751, 500)`（**0 像素误差**，冷编码 `20.6 ms` / 缓存 `0.15 ms`）+ 图表 OCR | **PASS（0 像素误差）** |
| **代码生成与长结构化 SVG** | `TTLLRUCache` 直通 `python3` 测试；`Pelican SVG` `8K/16K/32K` 及全档位 `100%` 闭合 `</svg>`（0 正文循环误杀） | **PASS（100% 合法）** |
| **工程与运行时稳定性** | `BUILD_RC=0`、`WARNINGS=0`、`SPILL_KERNELS=0`、`watchdog_faults=0`、单一默认无审查模型（`POST /v1/uncensor -> 403`） | **PASS** |

---

## 完整硬件配置与拓扑说明

HuaTeng 针对高性价比双路平台 + 魔改 22GB 图灵卡做了软硬件深度协同设计：

| 硬件模块 | 实测基准配置 | 在引擎中的核心分工 |
| :--- | :--- | :--- |
| **计算显卡** | **4× NVIDIA GeForce RTX 2080 Ti 22GB**（总计 `88 GiB VRAM`，`SM75`，`280W`） | TP=4 切分 INT4/FP16 权重、30 层 SWA-512 FP16 + 12 层 H2 Split-K Hot-VRAM-INT8 MLA、AnyRes-ViT |
| **卡间互联** | **2 组 NVLink 桥接**（`GPU0⇄GPU1`、`GPU2⇄GPU3` 各 **`51.56 GB/s`**）+ **PCIe Gen3 ×16** | 组内走 **NVLink 无损 FP16 归约**；跨组走 **双通道拆分 AllReduce**（`M>=16` 自动启用 Group-128 INT8 2× 压缩） |
| **主机处理器** | **双路 Intel Xeon Platinum 8222L @ 3.00 GHz**（36 核 72 线程，2 个 NUMA 节点） | NUMA 亲和性绑定、`<2 µs` 主机邮箱同步、L1/Tier-2/3 KV 与 Trie BPE、AVX-512 Engram 检索 |
| **系统内存** | **256 GB（可用 `247 GiB`）ECC DDR4-2133** | 驻留 **118.2 GiB** 4 层 Page-Cache Engram + **L1 无损 FP16 UVA** + **1M** Tier-2 锁页 UVA KV + Tier-3 前缀缓存 |
| **高速存储** | **1 TB NVMe SSD**（Lexar） | 快速冷加载与 Page-Cache 映射支撑 |
| **系统与工具链** | **Ubuntu 26.04 LTS**（内核 `7.0.0`）· **驱动 `580.196.07`** · **CUDA `12.8.93`** · **GCC `15.2`** | 纯 CMake + Ninja 原生编译，运行时零 Python / 零外部框架依赖 |

---

## 系统架构与 6 阶段运行逻辑详解

<div align="center">
  <img src="./docs/images/architecture.png" alt="HuaTeng v1.5.0 硬件拓扑与 6 阶段运行架构图" width="100%"/>
</div>

一条请求从进入 HTTP 网关到输出最后一个 Token，在 HuaTeng `v1.5.0` 内部按以下 **6 个严密协同的阶段**运转：

1. **阶段 1 — 零拷贝网关、`O(N)` Trie BPE 与 AnyRes-ViT 视觉前端**
   通过单遍零分配 **`TopLevelJsonIndex`** 一次解析 OpenAI（`/v1/chat/completions`、`/v1/responses`）与 Anthropic（`/v1/messages`）请求（消除 ~25 次重复全量扫描）。文本进入扁平 **`O(N)` Trie + 零分配整数对 BPE 分词器**（130K 仅需 **`62.1 ms`，提速 `1,846×`**，且 `://`、`::`、`->`、`":"`、`="` 等复合标点与官方 `tokenizer.json` 100% 逐位一致）。图像走原生 **27 层 AnyRes-ViT + 3D M-RoPE**（冷 `20.6 ms` / SHA-256 命中 **`0.15 ms`**，GUI 点击 **0 像素误差**）。对外 API 默认锁定单一无审查模型 `Hy4.1-flash-INT4`（Rank-2 增量 `3.94 MiB/GPU`）。

2. **阶段 2 — 独立常驻连续批处理调度器（`sched_thread_`）**
   将调度循环彻底剥离出 HTTP 请求线程，根治“先到请求被慢请求拖死”的问题：**短请求完成即刻返回**（错峰 C=4 墙钟耗时从 `16.9 s` 直降至 `2.18 s`），配合**动态 Prefill 切片**、**短请求打包抢占**、**单步 TP4 交错节拍器（`dec_steps = 1`）** 以及**独立 GPU 停滞看门狗**（0 故障）。

3. **阶段 3 — W4A8 混合 Prefill 与 4 级 1M 上下文 KV 引擎**
   Prefill 阶段调用原生 SM75 W4A8 矩阵内核（峰值 `4,988 tok/s`），KV 缓存跨越四层存储无缝协同：
   - **L1 常驻无损 FP16 UVA（`18.2 MiB`）**：锁页保存 30 层 SWA 环精确 FP16 快照，100K–121K 多轮续聊恢复仅需 **`2.86 ms`（提速 `107×`）** 且无多轮 INT8 反复量化漂移，让 **96K–121K 热会话 TTFT 稳定在 `172–201 ms`**；
   - **Tier-1 显存热层**：30 层 SWA-512 保持精确 FP16，12 层 DSA-MLA 启用 **Hot-VRAM-INT8** 直读，并支持 **System/Tools 前缀显存钉扎（最高 `3,072` Token）**；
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
git clone https://github.com/ZackO2o/Hy4.1-Flash-4x2080Ti.git
cd Hy4.1-Flash-4x2080Ti

cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build -j$(nproc)
```

### 3. 系统调优与启动服务
```bash
# 可选：开启显卡持久模式、280W 功耗墙、CPU 性能调度与透明大页
sudo ./scripts/hw_tune.sh

# 启动多协议生产推理服务（默认开启 1M 上下文 + 锁定单一无审查模型）
HUATENG_UNCENSOR_PATH=/data/adapters/hy41_uncensor_r2_magnus.safetensors \
  ./scripts/start_huateng.sh /data/models/Hy4.1-flash-INT4 8080 1048576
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
# 1. 健康检查（返回 version: "1.5.1"、缓存命中与看门狗全量遥测）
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
