# Backlog Experiments

Ideas that should not block the first Option A `M × K` run, but should be logged so we can run them once the pool and trainer exist.

---

## B1. XP-gate vs JSD-gate vs both (same `M × K` matrix)

**Why.** Seeds 0–7 show that **cross-play return** and **action JSD** do not rank partners the same way.

| Pair | Competence | XP (convention) | Mean action JSD (nats) |
|---|---|---|---|
| seed0 × seed1 | both in-band | clash (−145 / −85) | 0.34 (high) |
| seed0 × seed5 | both in-band | clash (−155 / −157) | 0.28 (high) |
| seed0 × seed7 | both in-band | **compatible (188 / 201)** | **0.26 (still high)** |

seed0 and seed7 pass JSD-as-diverse (they are not action-clones) but **fail** XP-as-diverse (they cook together). seed0 and seed1 pass **both** as diverse.

Action JSD across *all* off-diagonal pairs is fairly flat (mean 0.26, range ~0.18–0.35), so JSD alone barely clusters anyone. XP is the thing that actually separates “shared protocol” from “incompatible protocol.”

**Gates to freeze before the ablation**

- **Competence:** SP in **179–243** (±15% of seed0 SP ~211).
- **XP-diverse:** mean normalized XP `XP / sqrt(SP_i SP_j)` **≤ 0.5** (and raw XP well below both SPs). seed0×seed7 fails this (~0.9).
- **JSD-diverse:** mean occupancy JSD **≥ 0.25 nats**. Almost every pair currently passes; tighten only if later seeds produce near-0 JSD clones.

**Pools to train `A` on (same `K` set, same `A` seeds)**

1. **Both (primary).** In-band AND XP-diverse. Current core: `{seed0, seed1, seed5}` and later seeds that clash with that set. This is the pool the first matrix should use.
2. **JSD-only extras.** In-band, JSD-diverse, but XP-compatible with someone already in the pool (the seed0/seed7 pattern). Add those extras on top of pool 1.
3. **XP-only extras.** In-band, XP-diverse, but low JSD vs the pool (near-clone motors, different protocol) — none seen yet; include if later seeds look like that.
4. **Either.** Union of 2 and 3.

**What to compare**

- Held-out ZSC and train-pool return for the same `M` / `K` cells under pools 1 vs 2 vs 4.
- If pool 1 ≈ pool 2, XP-compatible / high-JSD extras (seed7-type) do **not** add usable partner diversity.
- If pool 2 hurts ZSC or flattens the `K` effect, those extras are skill-matched but protocol-redundant and should stay out of `P_train`.

**Do not block the first run on this.** First matrix uses pool 1 (both gates). This ablation is the follow-up once `M = 4` exists under pool 1.

---

## B2. Extra seeds until pool 1 has `M = 4` (+ held-out)

Keep sampling independent `fixed` seeds until at least **4 competence+XP-diverse** partners exist for `P_train`, plus **≥2** for `P_test` if we want held-out ZSC on day one. Stop after seeds 8–11 and only train more if that set still lacks `M = 4` under the both-gates pool. Re-run `eval_xp.py` and `eval_jsd.py` after 11 finishes and assign to pool 1 / 2 / 3 / reject.
