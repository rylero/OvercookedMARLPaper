# Experiment Plan: Partner Non-Stationarity vs. Diversity in Cooperative MARL

## 1. Research Goal & Falsifiable Hypotheses

Measure how **partner non-stationarity** (a learning partner changing over time at cadence `K`) affects **zero-shot coordination (ZSC)** in cooperative MARL — separated from **partner diversity** (`M`, pool size driving the partner) and from **mutual co-adaptation** (`A ↔ B` feedback).

### Pre-Registered Hypotheses
- **H1 (Non-stationarity vs. snapshot diversity):** Holding the *exact same* set of `B_live` snapshots \(\mathcal{S} = \{B_{\text{live}}(0), B_{\text{live}}(K), \dots\}\) and per-snapshot exposure fixed, **chronological sequential exposure** (`block K`) produces different held-out ZSC than **stationary `i.i.d.` mixture** over \(\mathcal{S}\) (primary mechanism: `i.i.d.` pressures `A`'s GRU to infer partner conventions in-context within an episode, whereas long `block K` promotes in-weight overwriting/forgetting).
- **H2 (Cadence `K` regime effect):** Varying snapshot sync cadence `K` trades off frequent small shifts (small `K`) against longer stationary windows punctuated by larger policy jumps \(\|B_{\text{live}}(t) - B_{\text{live}}(t-K)\|\) (large `K`), measurable via post-switch return drops and worst-snapshot retention.
- **H3 (Exogenous vs. endogenous non-stationarity):** Comparing decoupled `B_live` (`K = 1`) against a **live co-trained unshared `(A, B)` anchor** isolates the additional effect of mutual `A ↔ B` co-adaptation beyond exogenous partner movement.

---

## 2. Core Protocol: Two-Rollout Decoupled Training (Option A)

Every rollout step `t = 0, 1, ..., T - 1` runs **two parallel streams**:

1. **Stream 2 — Partner `B_live` (decoupled from `A`):**
   - A single live policy `B_live` trains continuously against a **fixed external partner pool** \(\mathcal{P}_{\text{train}}\) of size `M` (randomly sampling a pool partner \(C_j \in \mathcal{P}_{\text{train}}\) for each rollout / env).
   - `B_live` updates on **every** rollout (`T` updates total), following the **exact same trajectory** \(B_{\text{live}}(0), \dots, B_{\text{live}}(T-1)\) across every `K` condition (and can be pre-recorded once per `(M, B_seed)` to save ~50% GPU compute and guarantee bit-identical snapshots across all `K` and `i.i.d.` runs).
2. **Stream 1 — Subject `A` (measured for ZSC):**
   - `A` plays against frozen snapshot `B_fixed` and updates on **every** rollout (`T` updates total — identical gradient budget for every `K`).
   - **Sync rule (`block K`):** Every `K` episode-aligned rollouts, update `B_fixed ← copy(B_live(t))`.
   - **Stationary diversity-matched control (`i.i.d.`):** Instead of seeing `B_live`'s snapshots sequentially in time, split the `256` envs uniformly across the **exact same saved snapshot set** \(\mathcal{S}\) from `B_live`'s run. Same snapshots, same diversity, same skill distribution — **zero temporal non-stationarity**.
3. **Endogenous MARL anchor (mandatory reference):**
   - Standard **unshared co-trained `(A, B)` IPPO** under the exact same single-agent recipe (`T` updates each, both adapting to each other).

### Confounds Explicitly Removed
| Confound | How Option A removes it |
|---|---|
| **Update-count confound** (old `protocol_k.py`) | Both `A` and `B_live` update on **every** rollout (`T` total) regardless of `K`. |
| **LR / shaping asymmetry across pool partners** | Both `A` and `B_live` train continuously over the full run; `B_live`'s pool \(\mathcal{P}_{\text{train}}\) never changes. |
| **Snapshot diversity vs. temporal non-stationarity** | Every `(M, K)` cell is paired against an `i.i.d.` control over the **exact same snapshot set \(\mathcal{S}\)** produced by `B_live`. |
| **Mid-episode partner switching** | Rollouts align to **400-step OvercookedV2 episodes** (`num_steps = 200`, switching only every `2 × K` rollouts, or `num_steps = 400`), with identical env + GRU resets across all conditions. |
| **Single-agent PPO batching bug** | Training 1 agent (`256` actors instead of `512`) uses **`32` minibatches** (`8` traj/MB, matching `train.py`) and **full-batch advantage normalization**. |

---

## 3. Experimental Grid (Narrow & Deep for Statistical Power)

Rather than spreading 3 seeds across 16 cells, focus compute on high-power paired comparisons (`≥ 6–8` paired `A` seeds per cell, `≥ 2` independent partner-pool draws):

| Partner pool size `M` (for `B_live`) | `i.i.d.` (stationary over `B_live` snapshots) | `K = short` (fast sync, e.g. `1` ep) | `K = mid` (pilot-tuned) | `K = long` (large jumps, e.g. `32–64` eps) |
|---|---|---|---|---|
| **`M = 1`** | stationary control | fast sync | mid sync | slow sync |
| **`M = 4`** | stationary control | fast sync | mid sync | slow sync |
| **`M = 8`** *(secondary)* | stationary control | fast sync | — | slow sync |
| **Anchor** | Live unshared co-trained `(A, B)` IPPO | — | — | — |

- **How `B_live` samples from \(\mathcal{P}_{\text{train}}\):** Decide during the `M = 4` pilot between (a) **one random \(C_j\) per batch + LR floor** (keeps `B_live` actively drifting throughout training) vs. (b) **per-env uniform mixture + cosine LR** (mimics converging co-learner). Measure actual movement \(\text{JSD}(B_{\text{live}}(t) \,\|\, B_{\text{live}}(t-K))\) directly so partner drift is verified, not assumed.
- **Empirical `K` calibration:** Pick `K = short / mid / long` from the **measured post-switch recovery time** observed in the `M = 4` pilot rather than arbitrary powers of 2.

---

## 4. Partner Pool Construction & Step 0 Diversity Gate

1. **Pool generation:** Train independent self-play seeds using the verified `train.py --tag fixed` recipe (`demo_cook_simple`, `view=2`, `negative_rewards=True`, `random_agent_positions=True`, `sample_recipe_on_delivery=True`, `PaperActorCritic`, `29.95M` steps).
   - **Competence filter:** Keep only converged partners within a tight SP band (e.g., SP within `±10%` of the ~200–210 median) so XP drops reflect convention divergence, not undertrained partners.
   - **Disjoint pools:** Split converged partners into \(\mathcal{P}_{\text{train}}\) (`8` partners) and held-out \(\mathcal{P}_{\text{test}}\) (`≥ 4–6` partners), plus optional 2-fold CV (swap train/test roles) to increase held-out ZSC coverage.
2. **Step 0 Diversity Gate (`eval_xp.py`):**
   - Measure the full **role-split** SP/XP matrix (`agent_0` = signaller / left room, `agent_1` = receiver / right room) across 4 converged seeds (`seed0..3`).
   - Check that off-diagonal XP sits in the **Goldilocks zone** — meaningfully below SP (confirming distinct conventions) without sitting at an undecodable floor where ZSC is impossible under `indicate_successful_delivery=False`.
   - *Initial 2×2 preview (`seed0` converged vs. old 47% `seed1`):* `SP = 210.9 / 158.3`, `XP = -117.5 / 68.3` (`norm XP = -0.135`). Full converged 4×4 matrix in progress via `scripts/train_partner_seeds.sh`.

---

## 5. Training Recipe & Engineering Guardrails

Base hyperparameters matched to `train.py --tag fixed`:
- **Architecture:** `PaperActorCritic` (vmapped CNN + LayerNorm + `ScannedRNN` GRU, hidden `128`, split actor/critic heads)
- **Single-agent PPO (`A` and `B_live`):** `256` envs, episode-aligned rollouts (`200` or `400` steps), **`32` minibatches** (`8` trajectories/MB), `4` epochs, **full-batch advantage normalization**, `clip=0.2`, `gamma=0.99`, `gae_lambda=0.95`, `vf_coef=0.5`, `ent_coef=0.01`, `max_grad_norm=0.25`, `lr=2.5e-4`, `5%` linear warmup
- **Slot symmetry:** Train/evaluate `A` across both roles (`agent_0` signaller and `agent_1` receiver, 50/50 split across envs) and **report every metric per role** as well as pooled.
- **WSL2 crash resilience:** Save full `TrainState` (`params`, `opt_state`, `rng`, `update_idx`) at checkpoints so any `CUDA_ERROR_UNKNOWN` crash resumes cleanly without restarting the LR schedule.
- **Throughput optimization:** `jax.vmap` multiple `A` seeds in one process if VRAM allows (12 GiB RTX 5070 Ti).

---

## 6. Metrics & Diagnostics

1. **Primary metric — Held-out ZSC return:** Mean sparse return of `A` paired with \(\mathcal{P}_{\text{test}}\), reported **per role** (`agent_0` signaller vs. `agent_1` receiver) and pooled, evaluated **along training** (every cycle boundary, not just the final checkpoint, to eliminate recency bias).
2. **Partner-drift verification:** Pairwise action \(\text{JSD}(B_{\text{live}}(t) \,\|\, B_{\text{live}}(t-K))\) and return against fixed probes over time, proving how much `B_live` actually moves between syncs.
3. **Switch-boundary & mechanism diagnostics:**
   - Pre- vs. post-switch return drop and recovery curve at each `B_fixed ← B_live` sync.
   - Training-trajectory retention (return across all snapshots in \(\mathcal{S}\)).
   - Within-episode adaptation curve (steps `0–100` vs. `100–400` against \(\mathcal{P}_{\text{test}}\)) and optional GRU hidden-state partner-identity probe / memoryless MLP ablation to test the in-context inference mechanism.

---

## 7. Execution Checklist

- [x] **Step 0a — Build SP/XP evaluator:** Created `eval_xp.py` with role-split matrix and normalized XP reporting.
- [ ] **Step 0b — Finish converged 4-seed gate (running now):** `scripts/train_partner_seeds.sh 1 2 3` training `fixed` seeds `1, 2, 3` alongside existing `seed0`, auto-updating `runs/ippo/xp_matrix.json` after each seed.
- [ ] **Step 1 — Expand converged partner pool:** Train remaining converged seeds for \(\mathcal{P}_{\text{train}}\) + \(\mathcal{P}_{\text{test}}\) (competence-filtered, verified by full role-split SP/XP matrix + convention clustering).
- [ ] **Step 2 — Implement Option A trainer:** Episode-aligned rollouts, `32` minibatches + full-batch adv norm, full-state checkpoint resume, `B_live` trajectory recording, `block K` sync, matched `i.i.d.` snapshot control, and live unshared `(A, B)` anchor.
- [ ] **Step 3 — `M = 4` pilot:** Measure `B_live` drift JSD, post-switch recovery time (to calibrate `K`), and seed variance before launching the high-power sweep.
- [ ] **Step 4 — High-power sweep (`≥ 6–8` seeds) + held-out ZSC evaluation:** Run the finalized cells, evaluate per role across checkpoints, and generate summary tables/charts.
