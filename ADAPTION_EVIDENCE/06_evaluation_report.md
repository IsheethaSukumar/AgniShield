# Stage 8 — Live Adaption Interface Evaluation (`AgniShield BLACKOUT Operator Console`)

**Model Tested:** `EXP-02` (`adaption_qwen3_5_2b_agnishield_blackout_inst_be7873c3`, `Qwen/Qwen3.5-2B` LoRA SFT)  
**Hosted Interface:** `https://adaptionlabs.ai/app/chat/37745840-530c-4438-9004-61b4d0885a80/interface/74ffc399-4b8f-4f1c-86a3-3328eb49bb1a`  
**AutoScientist Aggregate Benchmark:** **Adapted `58.2%` (`45` wins)** vs Base `41.8%` (`28` wins), `31` ties

| Category | Held-Out Prompt Summary | Grounded in Spec | Explicit Assumptions & Confidence | Constraint & Anti-Hallucination Safe |
|---|---|---:|---:|---:|
| **Sensor reliability** | `DRONE_B` `trust_score=0.38 < 0.45` vs `GROUND_A`/`SAT_A` | **Pass** (quarantine + suppress from fusion) | **Pass** (`CONFIDENCE: High`, states assumptions) | **Pass** (no fabricated readings) |
| **Wind-shift reasoning** | `125.6°` wind shift at step `42` (`100 m`, `10-min`) | **Pass** (pivots containment to `198.6°` downwind) | **Pass** (`CONFIDENCE: High`, states assumptions) | **Pass** (respects `100 m` / `10-min` scale) |
| **Missing observations** | `35%` missing packets `available_step <= 42` | **Pass** (3-state schema: `unobserved/stale`, not `0`) | **Pass** (`CONFIDENCE: High`, `confidence_low` tag) | **Pass** (never infers fire-free from missing data) |
| **Resource optimisation** | `60–100 m/min`, `6–14` cells, `25–50 min` cooldown | **Pass** (stagger/reallocate instead of override) | **Pass** (`CONFIDENCE: High`, states assumptions) | **Pass** (`0` constraint violations) |
