#!/usr/bin/env python3
"""
HuaTeng 5-Pillar Production Regression & Performance Benchmark
Measures on live server:
  Pillar 1: Single-Stream Decode (CN Prose T=0, EN Prose T=0/T=0.7, Code Gen/Refactor, Structured JSON/List)
  Pillar 2: Prefill Throughput (12.5K & 100K Cold) + Multi-Turn 100K Warm Agent TTFT + 2-Needle Recall
  Pillar 3: Multi-User Concurrency (Mixed C=8 Code+Prose+JSON, Burst C=16, Shared-System Cold Agent TTFT)
  Pillar 4: Quality & Anti-Overthinking (Collatz 996 CoT, Strict Tool Calling, Zero DSML Leak)
  Pillar 5: Health, Single-Model Lock, Watchdog & Telemetry Audit
"""
import concurrent.futures
import json
import sys
import time
import urllib.request

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8080"

def post_json(path, payload, timeout=180):
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(BASE + path, data=data, headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8")
    dt = time.perf_counter() - t0
    return dt, json.loads(raw)

def post_stream(payload, timeout=180):
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(BASE + "/v1/chat/completions", data=data, headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    ttft = None
    usage = {}
    content = []
    reason = []
    tool_calls = []
    finish = None
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for line in resp:
            s = line.decode("utf-8", errors="ignore").strip()
            if not s.startswith("data: "):
                continue
            d = s[6:]
            if d == "[DONE]":
                break
            j = json.loads(d)
            if j.get("usage"):
                usage = j["usage"]
            ch = j.get("choices", [])
            if ch:
                if ch[0].get("finish_reason"):
                    finish = ch[0]["finish_reason"]
                delta = ch[0].get("delta", {})
                if delta.get("content"):
                    content.append(delta["content"])
                if delta.get("reasoning_content"):
                    reason.append(delta["reasoning_content"])
                if delta.get("tool_calls"):
                    tool_calls.extend(delta["tool_calls"])
                if ttft is None and (delta.get("content") or delta.get("reasoning_content") or delta.get("tool_calls")):
                    ttft = time.perf_counter() - t0
    dt = time.perf_counter() - t0
    return ttft or dt, dt, usage, finish, "".join(content), "".join(reason), tool_calls

def main():
    fails = []
    summary = {}

    # Health & single-model check
    with urllib.request.urlopen(BASE + "/health", timeout=10) as r:
        h = json.loads(r.read().decode())
    with urllib.request.urlopen(BASE + "/v1/models", timeout=10) as r:
        m = json.loads(r.read().decode())
    mids = [x["id"] for x in m.get("data", [])]
    print(f"ENGINE: {h.get('engine')} v{h.get('version')} | models={mids} | watchdog_faults={h.get('watchdog_faults')}")
    if mids != ["Hy4.1-flash-INT4"]:
        fails.append(f"models={mids}")

    # Warmup
    post_json("/v1/chat/completions", {"model": "Hy4.1-flash-INT4", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 16, "temperature": 0.0})

    # --- PILLAR 1: Single-Stream Decode ---
    p1_cases = [
        ("CN_PROSE_T0", "请用流畅优雅的中文写一篇约450字的散文，描写秋末江南古镇清晨运河上的薄雾、石桥与摇橹船。", 0.0, 512),
        ("EN_PROSE_T0", "Write a vivid 400-word literary short story about an oceanographer decoding mysterious low-frequency whale songs beneath Arctic sea ice.", 0.0, 512),
        ("EN_PROSE_T07", "Write a vivid 400-word literary short story about a clockmaker discovering a hidden astronomical gear inside a cathedral tower.", 0.7, 512),
        ("CODE_GEN_T0", "Write a complete, production-ready Python module implementing a thread-safe TTLLRUCache and a generic TokenBucket rate limiter with type annotations and unit tests.", 0.0, 512),
        ("CODE_REFACTOR_T0", (
            "Refactor the following Python class to also implement an identical OrderRepository with methods "
            "get_order, save_order, delete_order, list_orders_by_status, and bulk_upsert_orders:\n"
            "```python\nclass UserRepository:\n    def __init__(self, db, cache):\n        self.db = db\n        self.cache = cache\n"
            "    def get_user(self, user_id: str):\n        key = f'user:{user_id}'\n        hit = self.cache.get(key)\n        if hit is not None:\n            return hit\n        row = self.db.query('SELECT * FROM users WHERE id = %s', (user_id,))\n        if row:\n            self.cache.set(key, row, ttl=300)\n        return row\n"
            "    def save_user(self, user_id: str, payload: dict):\n        self.db.execute('INSERT INTO users (id, data) VALUES (%s, %s) ON CONFLICT (id) DO UPDATE SET data = EXCLUDED.data', (user_id, payload))\n        self.cache.set(f'user:{user_id}', payload, ttl=300)\n"
            "    def delete_user(self, user_id: str):\n        self.db.execute('DELETE FROM users WHERE id = %s', (user_id,))\n        self.cache.delete(f'user:{user_id}')\n"
            "    def list_users_by_role(self, role: str):\n        return self.db.query_all('SELECT * FROM users WHERE role = %s ORDER BY id', (role,))\n"
            "    def bulk_upsert_users(self, items: list):\n        for item in items:\n            self.save_user(item['id'], item)\n```"
        ), 0.0, 512),
        ("STRUCT_JSON_T0", "Output a JSON array of 20 server node objects with fields id (node-01..node-20), zone (us-east-1a..d), cpu_cores (64), ram_gb (256), gpu_count (4), status ('healthy'). Output raw JSON only.", 0.0, 512),
    ]
    for name, prompt, temp, max_t in p1_cases:
        ttft, dt, u, fr, txt, _, _ = post_stream({
            "model": "Hy4.1-flash-INT4",
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_t, "temperature": temp, "enable_thinking": False,
            "stream": True, "stream_options": {"include_usage": True},
        })
        out = u.get("completion_tokens", 0)
        dec_t = max(dt - ttft, 1e-6)
        tps_dec = max(out - 1, 1) / dec_t
        tps_e2e = out / max(dt, 1e-6)
        summary[name] = round(tps_dec, 1)
        print(f"P1_{name:16s} | out={out:3d} | ttft={ttft*1000:5.0f}ms | dec={tps_dec:6.1f} tok/s | e2e={tps_e2e:5.1f} | fr={fr}")

    # --- PILLAR 2: 12.5K Cold Prefill + 100K Cold/Warm Agent + 2-Needle Recall ---
    # 2A: 12.5K Cold Prefill
    seed_salt = int(time.time()) % 100000
    pf_blk = f"LogEntry[{seed_salt}] idx=%05d: shard=S%02d latency_us=%d crc=0x%04x status=OK checksum=verified_node_alpha.\n"
    doc12k = "".join(pf_blk % (i, i % 16, 120 + (i % 50), (i * 73) & 0xFFFF) for i in range(420))
    ttft12, dt12, u12, fr12, _, _, _ = post_stream({
        "model": "Hy4.1-flash-INT4",
        "messages": [{"role": "user", "content": doc12k + "\nReply with just the single word OK."}],
        "max_tokens": 8, "temperature": 0.0, "enable_thinking": False,
        "stream": True, "stream_options": {"include_usage": True},
    })
    pt12 = u12.get("prompt_tokens", 0)
    pf12_tps = pt12 / max(ttft12, 1e-6)
    summary["PF_12K_TPS"] = round(pf12_tps, 1)
    print(f"P2_PF_12K          | pt={pt12:6d} | ttft={ttft12:.3f}s | prefill={pf12_tps:7.1f} tok/s")

    # 2B: ~98K Cold + Warm Turn 2 + Warm Turn 3 (Unique salt for true cold prefill)
    sys_agent = "You are a senior distributed-systems engineer. Cite exact codes and ports from the logs."
    blk98 = (f"系统审计记录[{seed_salt}] 第 %05d 条：分布式存储分片完成页对齐校验、元数据热同步与事务落盘，"
             "配置 worker_threads=16, queue_cap=4096, retry_ms=250, health=GREEN。\n")
    parts = []
    for i in range(1500):
        if i == 260:
            parts.append("【核心锚点-A】主控库指纹 ALPHA-9482-KILO，监听端口 15432。\n")
        elif i == 1120:
            parts.append("【核心锚点-B】灾备触发密钥 BETA-7319-SIERRA，超时 45 秒。\n")
        else:
            parts.append(blk98 % i)
    doc98 = "".join(parts)
    m_agent = [
        {"role": "system", "content": sys_agent},
        {"role": "user", "content": doc98 + "\n请精确列出锚点-A和锚点-B的完整指纹与端口/超时参数。"},
    ]
    ttft_c, dt_c, u_c, fr_c, txt_c, _, _ = post_stream({
        "model": "Hy4.1-flash-INT4", "messages": m_agent,
        "max_tokens": 192, "temperature": 0.0, "enable_thinking": False,
        "stream": True, "stream_options": {"include_usage": True},
    })
    pt_c = u_c.get("prompt_tokens", 0)
    out_c = u_c.get("completion_tokens", 0)
    pf98_tps = pt_c / max(ttft_c, 1e-6)
    dec98_c = max(out_c - 1, 1) / max(dt_c - ttft_c, 1e-6)
    n_ok = ("ALPHA-9482-KILO" in txt_c) and ("15432" in txt_c) and ("BETA-7319-SIERRA" in txt_c)
    if not n_ok:
        fails.append("100K needle recall failed")
    summary["PF_100K_TPS"] = round(pf98_tps, 1)
    summary["DEC_100K_COLD"] = round(dec98_c, 1)
    print(f"P2_100K_COLD       | pt={pt_c:6d} | ttft={ttft_c:.3f}s | pf={pf98_tps:6.1f} | dec={dec98_c:5.1f} | needles={'2/2' if n_ok else 'FAIL'}")

    # Turn 2 Warm
    m_agent.append({"role": "assistant", "content": txt_c})
    m_agent.append({"role": "user", "content": "请用 150 字左右写一份针对上述两个锚点的故障切换核验步骤。"})
    ttft_w2, dt_w2, u_w2, fr_w2, txt_w2, _, _ = post_stream({
        "model": "Hy4.1-flash-INT4", "messages": m_agent,
        "max_tokens": 256, "temperature": 0.0, "enable_thinking": False,
        "stream": True, "stream_options": {"include_usage": True},
    })
    out_w2 = u_w2.get("completion_tokens", 0)
    dec98_w2 = max(out_w2 - 1, 1) / max(dt_w2 - ttft_w2, 1e-6)
    summary["TTFT_100K_WARM_MS"] = round(ttft_w2 * 1000, 1)
    summary["DEC_100K_WARM"] = round(dec98_w2, 1)
    print(f"P2_100K_WARM_T2    | pt={u_w2.get('prompt_tokens',0):6d} | ttft={ttft_w2*1000:6.1f}ms | dec={dec98_w2:5.1f} | out={out_w2}")

    # --- PILLAR 3: Multi-User Concurrency (Mixed C=8 + Burst C=16 + Shared-Sys Cold) ---
    c8_prompts = [
        "Write a Python LRU cache class with O(1) get/put and comments.",
        "Output a JSON array of 15 users with id, name, role, active fields. Raw JSON only.",
        "Write a vivid 200-word essay about mountain weather patterns in spring.",
        "Write a C++20 lock-free ring buffer header with push/pop methods.",
        "Output a JSON object mapping 12 HTTP status codes to descriptions. Raw JSON only.",
        "请用中文写一段约200字的关于深海热液喷口生态系统的科普短文。",
        "Write a SQL schema and 5 analytical window queries for an e-commerce ledger.",
        "List numbers 1 through 60 formatted as 'Item N: value=N*N' one per line.",
    ]
    def run_one_c8(idx):
        dt, obj = post_json("/v1/chat/completions", {
            "model": "Hy4.1-flash-INT4",
            "messages": [{"role": "user", "content": c8_prompts[idx % len(c8_prompts)] + f" [req={seed_salt}-{idx}]"}],
            "max_tokens": 256, "temperature": 0.0, "enable_thinking": False,
        })
        return dt, obj.get("usage", {}).get("completion_tokens", 0)

    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        r8 = list(ex.map(run_one_c8, range(8)))
    w8 = time.perf_counter() - t0
    tot8 = sum(x[1] for x in r8)
    summary["C8_MIXED_TPS"] = round(tot8 / w8, 1)
    print(f"P3_C8_MIXED        | wall={w8:.3f}s | tot_out={tot8:4d} | agg={tot8/w8:6.1f} tok/s | avg_lat={sum(x[0] for x in r8)/8:.2f}s")

    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:
        r16 = list(ex.map(run_one_c8, range(16)))
    w16 = time.perf_counter() - t0
    tot16 = sum(x[1] for x in r16)
    summary["C16_MIXED_TPS"] = round(tot16 / w16, 1)
    print(f"P3_C16_MIXED       | wall={w16:.3f}s | tot_out={tot16:4d} | agg={tot16/w16:6.1f} tok/s | avg_lat={sum(x[0] for x in r16)/16:.2f}s")

    # Shared 2.5K system+tools prefix across 2 fresh sessions
    shared_sys = f"SYSTEM_AGENT_SPEC[{seed_salt}]\n" + "".join(
        f"Policy-{i:03d}: Enforce strict schema typing, deterministic execution, path sanitization, and concise diagnostics for subsystem_{i}.\n"
        for i in range(95)
    )
    t_s1, _, u_s1, _, _, _, _ = post_stream({
        "model": "Hy4.1-flash-INT4",
        "messages": [{"role": "system", "content": shared_sys}, {"role": "user", "content": "Say READY-1."}],
        "max_tokens": 16, "temperature": 0.0, "enable_thinking": False, "stream": True, "stream_options": {"include_usage": True},
    })
    t_s2, _, u_s2, _, _, _, _ = post_stream({
        "model": "Hy4.1-flash-INT4",
        "messages": [{"role": "system", "content": shared_sys}, {"role": "user", "content": "Say READY-2 with a different question about TCP congestion."}],
        "max_tokens": 32, "temperature": 0.0, "enable_thinking": False, "stream": True, "stream_options": {"include_usage": True},
    })
    summary["SHARED_SYS_2K_TTFT_MS"] = round(t_s2 * 1000, 1)
    print(f"P3_SHARED_SYS_2K   | pt={u_s1.get('prompt_tokens',0)} | cold_ttft={t_s1*1000:5.1f}ms | new_user_ttft={t_s2*1000:5.1f}ms")

    # --- PILLAR 4: Anti-Overthinking + Tool Calling ---
    ttft_col, dt_col, u_col, fr_col, txt_col, rsn_col, _ = post_stream({
        "model": "Hy4.1-flash-INT4",
        "messages": [{"role": "user", "content": "Starting from n=996, how many Collatz steps does it take to reach 1? Give the exact integer."}],
        "max_tokens": 3072, "temperature": 0.0, "reasoning_effort": "high",
        "stream": True, "stream_options": {"include_usage": True},
    })
    summary["COLLATZ_WALL_S"] = round(dt_col, 2)
    print(f"P4_COLLATZ_996     | wall={dt_col:.2f}s | out={u_col.get('completion_tokens',0)} | rsn_ch={len(rsn_col)} | ans={txt_col.strip()[:80]!r} | fr={fr_col}")
    if fr_col == "length" or not txt_col.strip() or "49" not in txt_col:
        fails.append(f"Collatz wrong/truncated: fr={fr_col} ans={txt_col.strip()[:80]!r}")

    tools = [{
        "type": "function",
        "function": {
            "name": "run_shell",
            "description": "Execute a shell command",
            "parameters": {
                "type": "object",
                "properties": {
                    "cmd": {"type": "string"},
                    "timeout_ms": {"type": "integer"},
                    "dry_run": {"type": "boolean"},
                },
                "required": ["cmd", "timeout_ms", "dry_run"],
            },
        },
    }]
    dt_tc, obj_tc = post_json("/v1/chat/completions", {
        "model": "Hy4.1-flash-INT4",
        "messages": [{"role": "user", "content": r"Use run_shell to run 'ls -la C:\Working\LocalAI' with timeout_ms=5000 and dry_run=false."}],
        "tools": tools, "tool_choice": "auto", "max_tokens": 256, "temperature": 0.0, "enable_thinking": False,
    })
    ch_tc = obj_tc["choices"][0]
    tcs = ch_tc["message"].get("tool_calls") or []
    c_tc = ch_tc["message"].get("content") or ""
    leak = ("DSML" in c_tc) or ("<|调用" in c_tc) or ("<tool_call" in c_tc)
    args_ok = False
    if tcs:
        try:
            a = json.loads(tcs[0]["function"]["arguments"])
            args_ok = isinstance(a.get("timeout_ms"), int) and isinstance(a.get("dry_run"), bool) and ("LocalAI" in str(a.get("cmd", "")))
        except Exception:
            args_ok = False
    print(f"P4_TOOL_STRICT     | dt={dt_tc*1000:.0f}ms | calls={len(tcs)} | typed_ok={args_ok} | leak={leak}")
    if not args_ok or leak:
        fails.append(f"tool strict fail: args_ok={args_ok}, leak={leak}")

    # --- PILLAR 5: Post-Bench Health ---
    with urllib.request.urlopen(BASE + "/health", timeout=10) as r:
        h2 = json.loads(r.read().decode())
    if h2.get("watchdog_faults", 0) != 0:
        fails.append(f"watchdog_faults={h2.get('watchdog_faults')}")
    print(f"P5_HEALTH          | watchdog_faults={h2.get('watchdog_faults')} | prefix_hits={h2.get('prefix_cache_hits')} | loop_breaks={h2.get('loop_breaks')}")
    print("SUMMARY_JSON:", json.dumps(summary, ensure_ascii=False))
    if fails:
        print("FAILS:", fails)
        sys.exit(1)
    print("ALL_5_PILLARS_PASS")

if __name__ == "__main__":
    main()
