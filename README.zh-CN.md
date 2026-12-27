<div align="center">

<p>
  <a href="./README.md">English</a> &nbsp;|&nbsp;
  <a href="./README.zh-CN.md"><b>简体中文</b></a> &nbsp;|&nbsp;
  <a href="./README.ja.md">日本語</a>
</p>

<img src="./docs/images/hero_banner.png" alt="HuaTeng v1.0.0 — 4× RTX 2080 Ti 22GB 满血运行 Hy4.1-Flash" width="100%"/>

<br/><br/>

# HuaTeng (`v1.2.2`)

### **4 张 2018 年魔改 2080 Ti 22GB，硬刚 63.5B 满血多模态 MoE + 1M 上下文 + 峰值 504 tok/s！**

*100% 原创纯血 C++20 / CUDA SM75 推理引擎，专为 `Tencent-Hunyuan/Hy4.1-flash-INT4` 从零打造。零 Python、零 PyTorch、零寄存器溢出、无损精度（TVD = 0）。*

<p>
  <a href="https://github.com/ZackO2o/Hy4.1-Flash-4x2080Ti/releases/tag/v1.2.2"><img src="https://img.shields.io/badge/正式发行-v1.2.2-00e5ff?style=for-the-badge" alt="Release v1.2.2"/></a>
  <img src="https://img.shields.io/badge/CUDA-SM75_图灵架构-10d994?style=for-the-badge&logo=nvidia&logoColor=white" alt="CUDA SM75"/>
  <img src="https://img.shields.io/badge/内核审计-0_Spills_|_0_警告-3898ff?style=for-the-badge" alt="0 Spills"/>
  <img src="https://img.shields.io/badge/投机校验-TVD%3D0_数学无损-a878ff?style=for-the-badge" alt="TVD=0 Lossless"/>
  <a href="./LICENSE"><img src="https://img.shields.io/badge/开源协议-MITNC--1.0-fbbc24?style=for-the-badge" alt="MITNC-1.0 License"/></a>
</p>

</div>

---

## 为什么做 HuaTeng？

所有人都说：**2018 年的图灵卡（RTX 2080 Ti）早就跑不动新一代 63.5B MoE + 118 GiB Engram + 100 万上下文 + 原生视觉多模态大模型了。**

**HuaTeng `v1.0.0` 用实测数据正面击碎偏见！**

没有一行抄袭、没有一行 Python/PyTorch 胶水层，完全使用 **100% 原创 C++20 + 手写 SM75 PTX CUDA 内核**，将 4 张 22GB 魔改 **RTX 2080 Ti**（`88 GiB` 总显存 + `247 GiB` ECC DDR4 内存 + 双路 NVLink）的每一份带宽和算力榨干到物理极限：完整跑通 **`Tencent-Hunyuan/Hy4.1-flash-INT4`**（全量 63.5B 参数 + 118.2 GiB 4 层 DDR4 Engram + 27 层 AnyRes-ViT 视觉 + 1,048,576 超长上下文），实现**零降智（TVD = 0 数学无损）**与 **14/14 真实生产全场景一次通过**！

> **核心炸裂数据一览（4× RTX 2080 Ti 22GB 实机实测，零水分）：**
> - **单流 Decode 极速爆发**：冷启动峰值 **`315.6 tok/s`**（热命中 SpecMem 飙至 **`504.5 tok/s`**）；代码生成冷启 **`151.5 – 180.2 tok/s`**（热启 **`401.9 tok/s`**）；中文长散文 **`91.1 tok/s`** / 英文散文 **`85.2 tok/s`**
> - **Prefill 与 1M 超长上下文**：12.5K UVA Prefill 峰值 **`4,988 tok/s`**；**26K**（`4,910 tok/s` Prefill / `98.0 tok/s` Hot-VRAM-INT8 Decode）与 **52K**（`475 ms` 热恢复）三针跨引用大海捞针全部 **3/3 百分百精准命中**，原生支持 **`1,048,576` Token**
> - **高并发 & 错峰低延迟**：**16 并发**聚合 **`432 tok/s`**（8 并发 **`331 tok/s`**）；引入独立常驻调度线程 `sched_thread_` 后，错峰 C=4 首字延迟仅 **`401 ms`**、端到端耗时从 `16.9 s` 暴降至 **`2,185 ms`（提速 7.7 倍）**
> - **原生 27 层 AnyRes-ViT + 3D M-RoPE 视觉**：空间定位 `vision_box_2d` **0 像素误差**（冷编码 `20.6 ms` / SHA-256 缓存命中 **`0.15 ms`**）
> - **无审查权重热切换开关**：Rank-2 增量每卡仅占 **`3.94 MiB`**，对外 API 默认开启，支持单请求动态开关零重载
> - **极致工程洁癖**：单二进制零外部运行时依赖，**0 编译警告**、**0 寄存器溢出内核（0 Spills）**、启动 CUDA Graph 预捕获仅 **`220 ms`**

---

## 实测性能与质量全景看板

<div align="center">
  <img src="./docs/images/benchmarks.png" alt="HuaTeng v1.0.0 实测性能与质量看板" width="100%"/>
</div>

### 单流解码速度（`TVD = 0` 数学无损投机）

| 测试场景 | 冷启动实测速度 | 热命中 SpecMem | 核心加速技术 |
| :--- | :---: | :---: | :--- |
| **纯 M=1 基准（关闭投机）** | **`96.6 tok/s`** | — | `10.35 ms/tok` 手写 SM75 W4A16 GEMV + NVLink FP16 |
| **中文散文（`T=0.0` / `T=0.7`）** | **`91.1` / `83.0 tok/s`** | — | DFly2.1（`1.36 ms`）+ 单 CTA Top-32 Cert-INT8 LM-Head 重排（`12 µs`） |
| **英文散文（`T=0.0` / `T=0.7`）** | **`85.2` / `84.2 tok/s`** | — | 耦合 Gumbel-Max 无损校验（与基础采样分布完全一致） |
| **代码生成（Python / C++20）** | **`151.5 – 180.2 tok/s`** | **`201 – 401.9 tok/s`** | DFly2.1 + LC-Head + SpecMem 零开销兄弟分支 |
| **结构化 / 序列输出（1..100）** | **`288.1 – 315.6 tok/s`** | **`504.5 tok/s`** | 树验证 + 精简 CUDA Graph 全图重放 |

### Prefill 吞吐、1M 长上下文与多用户并发

| 评测项 | 实测指标 | 精度与延迟表现 |
| :--- | :---: | :--- |
| **4K Prefill** | **`4,427.5 tok/s`** | `917 ms` 完成，原生 SM75 W4A8 分块计算 |
| **12.5K UVA Prefill** | **`4,988 tok/s`** | 峰值吞吐，NUMA 绑定零拷贝 |
| **26K 三针大海捞针（`pt=26,081`）** | **`4,910 tok/s`** Prefill · **`98.0 tok/s`** Decode | **3/3 精确命中** · Tier-3 内存热恢复仅 **`441 ms`** |
| **52K 跨引用三针（`pt=52,080`）** | **`~4,900 tok/s`** Prefill | **3/3 精确命中** · Tier-3 热恢复 **`475 ms`** |
| **142.5K 三针 RULER（`pt=142,577`）** | **`4,983.9 tok/s`** Prefill · **`87.6 tok/s`** Decode | **3/3 全中** · NVLink 主从 DSA 广播 + 异步 Engram（较 v1.0 **提速 +23%**） |
| **1M 同质干草堆三针（`pt=996,158`）** | **`3,892.6 tok/s`** Prefill（`297.6 s` 端到端） | **3/3 全中** · 100% 精确 12-Probe + 18 步二分选优 + NVLink 主从广播 |
| **错峰 C=4（1.5K 提示词，150ms 间隔）** | **`401 ms` TTFT** · **`2,185 ms` 总耗时** | 独立 `sched_thread_` 消除 HTTP 线程劫持（**提速 7.7×**） |
| **8 并发突发（C=8）** | **`311 – 331 tok/s`** 聚合 | 单用户约 **`39 – 41 tok/s`** |
| **16 并发突发（C=16）** | **`348 – 432 tok/s`** 聚合 | 单用户约 **`22 – 27 tok/s`** · 跨 PCIe 触发 Group-128 INT8 2× 压缩通信 |

### 生产级真实场景端到端验收（`14 / 14 全部通过`）

| 验收维度 | 覆盖场景 | 实测结论 |
| :--- | :--- | :---: |
| **超长上下文大海捞针** | 26K 与 52K 三针多位置跨引用（`SHARD_774`、`2400ms`、`INC-2026-99312`） | **PASS（3/3 零失误）** |
| **工具调用与无工具防泄漏** | 工具矩阵 **18/18** + 无工具/`tools=[]`/SSE/`tool_choice=none` **6/6** Logit 级原生屏蔽 | **PASS（0 标签泄漏）** |
| **拒答与幻觉控制（三口径）** | 默认 / `+base` / `+uncensored` 两档全 **12/12 = 100%**（零编造化学式/事实） | **PASS（100%）** |
| **视觉多模态理解与定位** | **9/9 全过**（颜色/形状/中英 OCR/计数/布局/多图/流式/视觉+工具+思考，`0` 像素误差） | **PASS（9/9）** |
| **超长复杂 SVG 生成** | `high pelican` 8192 预算测试（基础版 `12.5 KB` / 无审查版 `11.6 KB`） | **PASS（100% 合法 XML，`stop` 完结）** |
| **压测后显存与热稳定性** | 剩余显存 `322 / 426 / 426 / 426 MiB` · 温度 `72/70/59/50 °C` · `watchdog_faults=0` | **PASS** |

---

## 完整硬件配置与拓扑说明

HuaTeng 针对高性价比双路老平台 + 魔改 22GB 图灵卡做了软硬件深度协同设计：

| 硬件模块 | 实测基准配置 | 在引擎中的核心分工 |
| :--- | :--- | :--- |
| **计算显卡** | **4× NVIDIA GeForce RTX 2080 Ti 22GB**（总计 `88 GiB VRAM`，`SM75`，`280W`） | TP=4 切分 INT4/FP16 权重、30 层 SWA-512 FP16 KV + 12 层 Hot-VRAM-INT8 MLA KV、AnyRes-ViT |
| **卡间互联** | **2 组 NVLink 桥接**（`GPU0⇄GPU1`、`GPU2⇄GPU3` 各 **`51.56 GB/s`**）+ **PCIe Gen3 ×16** | 组内走 **NVLink 无损 FP16 归约**；跨组走 **双通道拆分 AllReduce**（`M>=16` 自动启用 Group-128 INT8 2× 压缩） |
| **主机处理器** | **双路 Intel Xeon Platinum 8222L @ 3.00 GHz**（36 核 72 线程，2 个 NUMA 节点） | NUMA 亲和性绑定、`<2 µs` 主机邮箱同步、Tier-2/3 KV 调度与 AVX-512 Engram 检索 |
| **系统内存** | **256 GB（可用 `247 GiB`）ECC DDR4-2133** | 驻留 **118.2 GiB** 4 层 Page-Cache Engram + **1M 上下文** Tier-2 锁页 UVA KV + Tier-3 前缀缓存 |
| **高速存储** | **1 TB NVMe SSD**（Lexar） | 快速冷加载与 Page-Cache 映射支撑 |
| **系统与工具链** | **Ubuntu 26.04 LTS**（内核 `7.0.0`）· **驱动 `580.196.07`** · **CUDA `12.8.93`** · **GCC `15.2`** | 纯 CMake + Ninja 原生编译，运行时零 Python / 零外部框架依赖 |

---

## 系统架构与 6 阶段运行逻辑详解

<div align="center">
  <img src="./docs/images/architecture.png" alt="HuaTeng v1.0.0 硬件拓扑与 6 阶段运行架构图" width="100%"/>
</div>

一条请求从进入 HTTP 网关到输出最后一个 Token，在 HuaTeng 内部按以下 **6 个严密协同的阶段**运转：

1. **阶段 1 — 多协议网关与 AnyRes-ViT 视觉前端**
   原生兼容 OpenAI（`/v1/chat/completions`、`/v1/responses`）与 Anthropic（`/v1/messages`）流式协议。输入图像经原生 **27 层 AnyRes-ViT + 3D M-RoPE** 动态切片编码（冷耗时 `20.6 ms`，基于 SHA-256 视觉缓存命中仅 **`0.15 ms`**）。每条请求可通过字段实时切换 **Rank-2 无审查增量（每卡仅 `3.94 MiB`）**，无需重载模型。

2. **阶段 2 — 独立常驻连续批处理调度器（`sched_thread_`）**
   将调度循环彻底剥离出 HTTP 请求线程，彻底根治“先到请求被同批次慢请求拖死”的问题：**短请求生成完立刻瞬时返回**（错峰 C=4 墙钟耗时从 `16.9 s` 直降至 `2.18 s`），配合**动态 Prefill 切片**、**短请求打包抢占**以及 **单步 TP4 交错节拍器（`dec_steps = 1`）**，确保大 Prompt 灌入时正在解码的用户绝不卡顿。

3. **阶段 3 — W4A8 混合 Prefill 与 3 级 1M 上下文 KV 引擎**
   Prefill 阶段调用原生 SM75 W4A8 矩阵内核（峰值 `4,988 tok/s`）。KV 缓存跨越三层存储无缝协同：
   - **Tier-1 显存热层**：30 层 SWA-512 保持完整 FP16，12 层 DSA-MLA 启用 **Hot-VRAM-INT8** 压缩直读；
   - **Tier-2 NUMA 锁页 UVA 池**：最高支撑 **1,048,576 Token**，由 **12/12 DSA 稀疏索引器**精准按需拉取 Top-K；
   - **Tier-3 主机前缀缓存 + Eviction-Bloom**：26K/52K 多轮前缀 `441–475 ms` 瞬时恢复；独创 **2-Pass 全文稀有度保护（Salience Guard）+ Eviction-Bloom 热补丁**，确保长文深处的罕见“针”永不被驱逐。

4. **阶段 4 — 原生 SM75 TP4 计算核心与 DDR4 异步 Engram**
   4 张 2080 Ti 并行推进全部 **42 层网络**（12 层 DSA-MLA + 30 层 SWA-512，128 路由专家选 16 + 1 共享专家），所有算子全部通过 `ptxas` **0 寄存器溢出**审计。**118.2 GiB 4 层 DDR4 Engram** 在 DFly2.1 起草窗口内完成根节点异步预计算（零阻塞开销）。AllReduce 完美匹配物理拓扑：NVLink 组内保持精确 FP16（`51.56 GB/s`），跨 PCIe 组间在 `M < 16` 走 `<2 µs` 主机邮箱，在 `M >= 16` 自动启用 **Group-128 INT8 2× 带宽压缩**。

5. **阶段 5 — DFly2.1 无损投机树与精简 CUDA Graph**
   融合 **DFly2.1 + LC-Head + ConfHead + SpecMem** 构建多分支候选树（`2..5` Token 命中自动并入零开销兄弟分支，不盲目绕过）。验证前运行 **单 CTA Top-32 Per-Row Cert-INT8 LM-Head 重排内核**（仅 `12 µs`、`63` 寄存器、`0` 溢出），大幅抬升接收率；目标模型采用 **耦合 Gumbel-Max（`TVD = 0`）** 校验，在数学上保证输出分布与未加速时完全等价。常用 Decode/Verify 形状启动时仅用 **`220 ms`** 完成 CUDA Graph 预捕获。

6. **阶段 6 — 零泄漏 DSML / 工具调用状态机与确定性流式输出**
   内置强化版混合全角/半角 DSML 解析器（精准拦截 `<｜DSML｜>`、`<dsml:` 等变体，工具调用 **0% 标签泄漏**）；施加**仅作用于生成段的重复惩罚**与**分阶段 32-gram 循环熔断**（彻底避免长 SVG/代码的误杀）；结合**按比例自适应思考预算 + 32 Token 句界软收尾**，让超长推理和复杂代码稳稳落袋（`finish_reason: "stop"`）。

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
hf download tencent/Hy4.1-flash-INT4 --local-dir /data/models/Hy4.1-flash-INT4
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

# 启动多协议生产推理服务（默认开启 1M 上下文）
./scripts/start_huateng.sh /data/models/Hy4.1-flash-INT4 8080 1048576

# 如需挂载热切换 Rank-2 无审查增量权重（每卡仅占 3.94 MiB）：
HUATENG_UNCENSOR_PATH=/data/adapters/hy41_uncensor_r2_magnus.safetensors \
  ./scripts/start_huateng.sh /data/models/Hy4.1-flash-INT4 8080 1048576
```

### 4. 无审查增量包格式与配置说明
HuaTeng 通过 **`3.94 MiB/GPU`** 的 `safetensors` Rank-2 投影包实现**零重载热切换**（`--uncensor-pack` 显式指定，或 `--serve` 模式自动探测 `/data/adapters/hy41_uncensor_r2_magnus.safetensors` / `hy41_uncensor_r2.safetensors`；附加 `--uncensor-off` 可改为默认关闭），并可选联动 **`0.76 MiB`** DFly2.1 仅起草端对齐包（环境变量 `HUATENG_DFLY_UNC_PACK`）：

| 文件类型 | 必需 Tensor（`safetensors`） | 数据类型与精确维度 | 配置要点 |
| :--- | :--- | :--- | :--- |
| **主模型 Rank-2 开关包（`3.94 MiB`）** | `u_attn`, `v_attn`, `u_ffn`, `v_ffn`, `scales` | `F32 [42, 2, 3072]` ×4 + `F32 [42, 3]` | `scales[l] = [attn, shared_ffn, routed_ffn]`；默认生效 `L05–L41`（`[1, 1, 0]`，74 writers），预折叠进 NVLink AR 内核零延迟 |
| **可选 DFly2.1 起草对齐包（`0.76 MiB`）** | `dfly_unc_A`, `dfly_unc_B`, `dfly_unc_bias`（可选） | `F16/BF16 [R, 3072]`, `[3072, R]`, `[3072]`（`1 ≤ R ≤ 64`） | 仅作用于投机起草端（目标校验 `TVD = 0` 无损），随无审查开关自动同步启停 |

- **Model ID 别名切换**（兼容任意 OpenAI 客户端）：`Hy4.1-flash-INT4`（默认开启）、`Hy4.1-flash-INT4+uncensored`（强制开启）、`Hy4.1-flash-INT4+base` / `+stock`（切回官方原版对齐）。
- **运行时全局热切换**：`GET /v1/uncensor` 查询状态；`POST /v1/uncensor` 传入 `{"enabled": true|false}` 实时切换。
- 完整字节布局、投影公式与 Python 构建脚本详见 **[docs/UNCENSOR_FORMAT.md](./docs/UNCENSOR_FORMAT.md)**。

### 5. 健康检查与 API 调用
```bash
# 1. 健康检查（返回 version: "1.2.2" 与全量运行遥测）
curl -s http://127.0.0.1:8080/health | jq .

# 2. OpenAI 兼容对话接口（支持流式、视觉、工具调用、思考模式与 JSON Schema）
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Hy4.1-flash-INT4",
    "messages": [{"role": "user", "content": "请用 C++20 写一个无锁 SPSC 环形队列。"}],
    "temperature": 0.7,
    "max_tokens": 2048
  }'

# 3. 单请求动态开关无审查权重（默认 true，传入 false 即切回原生对齐权重）
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Hy4.1-flash-INT4",
    "uncensored": false,
    "messages": [{"role": "user", "content": "你好！"}]
  }'
```

开箱即用的接口列表：
- `POST /v1/chat/completions` — OpenAI Chat Completions（SSE 流式、视觉多模态、工具调用、JSON FSM、Thinking）
- `POST /v1/responses` — OpenAI Responses API
- `POST /v1/messages` — Anthropic Messages API
- `POST /v1/adapters/lora/load` & `/v1/adapters/steering/load` — LoRA 与 Steering 向量热插拔
- `GET /health` & `GET /metrics` — 实时吞吐、缓存命中率、看门狗监控指标

---

## 开源协议

本项目采用 **[MIT + NO CLAUDE License (MITNC-1.0)](./LICENSE)**（`SPDX-License-Identifier: LicenseRef-MITNC-1.0`）。

Copyright (c) 2026 **ZackO2o**.

除 [`LICENSE`](./LICENSE) 第 2 条明确列出的被排除方（Anthropic, PBC 及其关联方、爬虫、模型与训练管线）外，任何人或组织均可免费使用、复制、修改、合并、发布、分发、再许可及销售本作品。
