<div align="center">

<p>
  <a href="./README.md">English</a> &nbsp;|&nbsp;
  <a href="./README.zh-CN.md"><b>简体中文</b></a> &nbsp;|&nbsp;
  <a href="./README.ja.md">日本語</a>
</p>

<img src="./docs/images/hero_banner.png" alt="HuaTeng v1.3.2 — 4× RTX 2080 Ti 22GB 满血运行 Hy4.1-Flash" width="100%"/>

<br/><br/>

# HuaTeng (`v1.3.2`)

### **4 张 2018 年魔改 2080 Ti 22GB，硬刚 63.5B 满血多模态 MoE + 1M 上下文 + 172 ms 十万字热首字 + 峰值 504.5 tok/s！**

*100% 原创纯血 C++20 / CUDA SM75 推理引擎，专为 `Tencent-Hunyuan/Hy4.1-flash-INT4` 从零打造。零 Python、零 PyTorch、零寄存器溢出、无损精度（TVD = 0）、根治十万字卡顿与“雷霆大思考”。*

<p>
  <a href="https://github.com/ZackO2o/Hy4.1-Flash-4x2080Ti/releases/tag/v1.3.2"><img src="https://img.shields.io/badge/正式发行-v1.3.2-00e5ff?style=for-the-badge" alt="Release v1.3.2"/></a>
  <img src="https://img.shields.io/badge/CUDA-SM75_图灵架构-10d994?style=for-the-badge&logo=nvidia&logoColor=white" alt="CUDA SM75"/>
  <img src="https://img.shields.io/badge/内核审计-0_Spills_|_0_警告-3898ff?style=for-the-badge" alt="0 Spills"/>
  <img src="https://img.shields.io/badge/投机校验-TVD%3D0_数学无损-a878ff?style=for-the-badge" alt="TVD=0 Lossless"/>
  <a href="./LICENSE"><img src="https://img.shields.io/badge/开源协议-MITNC--1.0-fbbc24?style=for-the-badge" alt="MITNC-1.0 License"/></a>
</p>

</div>

---

## 为什么做 HuaTeng？

所有人都说：**2018 年的图灵卡（RTX 2080 Ti）早就跑不动新一代 63.5B MoE + 118 GiB Engram + 100 万上下文 + 原生视觉多模态 + 长程代码 Agent 了。**

**HuaTeng `v1.3.2` 用真实生产数据正面击碎偏见！**

没有一行抄袭、没有一行 Python/PyTorch 胶水层，完全使用 **100% 原创 C++20 + 手写 SM75 PTX CUDA 内核**，将 4 张 22GB 魔改 **RTX 2080 Ti**（`88 GiB` 总显存 + `247 GiB` ECC DDR4 内存 + 双路 NVLink）的每一份带宽和算力榨干到物理极限：完整跑通 **`Tencent-Hunyuan/Hy4.1-flash-INT4`**（全量 63.5B 参数 + 118.2 GiB 4 层 DDR4 Engram + 27 层 AnyRes-ViT 视觉 + 1,048,576 超长上下文），实现**零降智（TVD = 0 数学无损）**、**100K 上下文热首字 `172–201 ms`** 以及 **零退化循环（彻底终结“雷霆大思考”）**！

> **核心实测数据一览（4× RTX 2080 Ti 22GB 实机实测，零水分）：**
> - **单流 & 超长上下文 Decode 极速爆发**：冷启动峰值 **`315.6 tok/s`**（热命中 SpecMem 飙至 **`504.5 tok/s`**）；代码生成冷启 **`138.8 – 180.2 tok/s`**（热启 **`401.9 tok/s`**）；**211K RULER** 解码高达 **`128.8 tok/s`（3/3 全中）**；**121K** 冷启 **`112.3 tok/s`** / 热启 **`85.2 tok/s`（H2 Split-K 提速 +34%）**；中英散文 **`91.1 / 85.6 tok/s`**
> - **100K–1M 超长上下文断层突破**：**`O(N)` Trie + 零分配 BPE 分词器**将 130K 分词从 `114.5 s` 压至 **`62.1 ms`（提速 1,846×）**且标点切分与官方 100% 逐位一致（`://`、`::`、`->`）；**L1 常驻无损 FP16 UVA 零拷贝缓存**将 100K–121K KV 恢复从 `308.2 ms` 压至 **`2.86 ms`（提速 107×）**，**96K–121K 长会话热首字（TTFT）从 `70–250 s` 直降至 `172–201 ms`**；**1M RULER（`pt=996,158`）**以 **`3,892.6 tok/s`** Prefill（峰值 `4,988 tok/s`）实现 **3/3 全中**
> - **彻底终结“雷霆大思考” & Agent 极致丝滑**：独创 **L1 栈哈希 3/4-Gram 思考句干循环熔断器（`0.8 µs`）** + **4 档 `reasoning_effort` 预算**（`low=512 / medium=1280 / high<=2048 / xhigh=8192`），`Collatz 996` 思考耗时从 `23.31 s` 直降至 **`5.04 s`（提速 4.6×）**，零无限思考卡死；**5 轮自主修 Bug Agent 仅用 `3.46 s`**，严格 Schema 类型校验 + **0% 工具标签泄漏**
> - **高并发 & 错峰低延迟**：**8 并发**聚合 **`355.8 tok/s`**、**16 并发**聚合 **`432 tok/s`**；独立常驻调度线程 `sched_thread_` 让错峰 C=4 首字延迟仅 **`401 ms`**、总耗时从 `16.9 s` 暴降至 **`2,185 ms`（提速 7.7×）**
> - **原生 27 层 AnyRes-ViT + 3D M-RoPE 视觉操控**：GUI 控件点击坐标定位 **`(750, 500)` 0 像素误差**（冷编码 `20.6 ms` / SHA-256 缓存命中 **`0.15 ms`**）
> - **对外单一默认无审查模型**：公开 API 仅开放 `Hy4.1-flash-INT4`，内置 **Rank-2 无审查增量（每卡仅 `3.94 MiB`、零额外延迟）**默认锁定开启，零模型分叉干扰
> - **极致工程洁癖**：单二进制零外部运行时依赖，**0 编译警告**、**0 寄存器溢出内核（0 Spills）**、**0 看门狗故障**

---

## 实测性能与质量全景看板

<div align="center">
  <img src="./docs/images/benchmarks.png" alt="HuaTeng v1.3.2 实测性能与质量看板" width="100%"/>
</div>

### 单流与超长上下文解码速度（`TVD = 0` 数学无损投机）

| 测试场景 | 冷启动实测速度 | 热命中 SpecMem | 核心加速技术 |
| :--- | :---: | :---: | :--- |
| **纯 M=1 基准（关闭投机）** | **`96.6 tok/s`** | — | `10.35 ms/tok` 手写 SM75 W4A16 GEMV + NVLink FP16 |
| **中文 / 英文散文（`T=0.0`）** | **`91.1` / `85.6 tok/s`** | — | DFly2.1 + 单 CTA Top-32 Cert-INT8 LM-Head 重排（`12 µs`）+ 高熵平直 `M=1` 旁路 |
| **代码生成（`TTLLRUCache` / `SPSC`）** | **`138.8 – 180.2 tok/s`** | **`201 – 401.9 tok/s`** | DFly2.1 + LC-Head + SpecMem 兄弟分支（代码直通 `python3` 运行通过） |
| **结构化 / 序列输出（1..100）** | **`288.1 – 315.6 tok/s`** | **`504.5 tok/s`** | 零开销树验证 + 启动预捕获精简 & `top64` CUDA Graph |
| **121K 上下文解码（`H2 Split-K S=4`）** | **`112.3 tok/s`** | **`81.3 – 85.2 tok/s`** | 单 Warp 单行 H2 共享 Split-K FlashMLA（`draft -49.5%`，`verify -21%`） |
| **211K RULER 解码（3/3 全中）** | **`128.8 tok/s`** | — | H2 Split-K 热显存 + Tier-2 NUMA UVA + 12/12 DSA 稀疏索引 |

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

### 生产级真实场景 & 用户视角全套验收（`v1.3.2` 实机审计）

| 验收维度 | 覆盖场景 | 实测结论 |
| :--- | :--- | :---: |
| **超长上下文大海捞针（26K–1M）** | 26K、52K、121K、142K、211K 与 1M（`996K`）三针跨引用精准检索 | **PASS（全档 3/3 零失误）** |
| **防“雷霆大思考”与四档思考预算** | `none=0`/`low=512`/`medium=1280`/`high<=2048`/`xhigh=8192`；`Collatz 996` `5.04 s`（4.6×）；中文开放题 `7.05 s`（-79%） | **PASS（0 退化循环）** |
| **自主代码 Agent 与工具调用** | 5 轮自主修 Bug Agent（`3.46 s`）、并行多工具（`0.84 s`）、Windows 反斜杠/PS1/Bash、严格参数类型、无工具屏蔽 | **PASS（0% 标签泄漏）** |
| **视觉多模态与电脑 GUI 操控** | 9/9 视觉 QA + GUI 屏幕点击坐标定位 `(750, 500)`（**0 像素误差**，冷编码 `20.6 ms` / 缓存 `0.15 ms`） | **PASS（0 像素误差）** |
| **代码生成与长结构化 SVG** | `TTLLRUCache` 直通 `python3` 测试（`138.8 tok/s`）；`Pelican SVG` `high/medium/none` 全部闭合 `</svg>` | **PASS（100% 合法）** |
| **工程与运行时稳定性** | `BUILD_RC=0`、`WARNINGS=0`、`SPILL_KERNELS=0`、`watchdog_faults=0`、单一默认无审查模型 | **PASS** |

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
  <img src="./docs/images/architecture.png" alt="HuaTeng v1.3.2 硬件拓扑与 6 阶段运行架构图" width="100%"/>
</div>

一条请求从进入 HTTP 网关到输出最后一个 Token，在 HuaTeng `v1.3.2` 内部按以下 **6 个严密协同的阶段**运转：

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
# 1. 健康检查（返回 version: "1.3.2"、缓存命中与看门狗全量遥测）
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
