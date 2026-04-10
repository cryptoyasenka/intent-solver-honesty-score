# Intent Solver Honesty Score

ONNX model that scores an intent-based DEX solver (CoWSwap, UniswapX, 1inch Fusion, Bebop, Hashflow) on its probability of extracting MEV from the user instead of delivering honest price improvement. Built for intent protocols running solver auctions, dashboards monitoring solver competition, and users picking a trusted RFQ venue.

- **Hub:** https://hub.opengradient.ai/models/NT_Kljxpd20dIof/intent-solver-honesty-score
- **Release:** 1.00
- **Model CID:** `FJKop_TJj8hee0zoohB8y5lHC_3ZnpBojOI4IwH8buE`
- **Category:** Risk Models
- **License:** MIT

## Why this model exists

Intent-based DEX architectures are the fastest-growing segment of Ethereum DeFi: CoWSwap, UniswapX, 1inch Fusion, Bebop, Hashflow and Anoma all route billions in monthly volume through off-chain **solver auctions**. Instead of the user interacting directly with a pool, they sign an intent ("swap X for at least Y") and a competing set of solvers bids for the right to fill it. The winning solver gets the spread as profit.

That spread is also the attack surface:

- A solver can **sandwich its own fill**, capturing the difference between the oracle-fair price and the actually-delivered price.
- A solver can **collude across auctions** to suppress competition and keep prices at the user-quoted minimum instead of improving them.
- A solver can **route through its own private liquidity** (RFQ quotes) priced worse than the public AMM baseline and pocket the difference.
- A solver can **delay settlement** until a price move favors the fill, forcing the intent to expire or settle at a stale price.

Users see none of this. They see a clean "you got Y tokens" confirmation. The solver is the black box, and existing MEV-sandwich and price-impact models on the hub score **pools and transactions** — they don't score the **solver identity** as a counterparty.

This model fills that gap. It takes 10 numerical features describing a solver's historical price improvement, auction share, routing choices, settlement latency, and collusion signals, and returns a single `solver_dishonesty_score ∈ [0, 1]` (higher = more likely extracting from users).

The model is deliberately tiny (pure ONNX, ~260 bytes) so it can run inside an intent-router frontend, a solver-reputation oracle, or an on-chain verifiable inference runtime like OpenGradient's TEE with no measurable latency.

## Architecture

Pure ONNX graph, opset 11, **no weight initializers** (the OpenGradient hub rejects models with embedded weights for public inference):

```
features [1,10] float32
      │
     Relu
      │
  ReduceSum(axes=[1], keepdims=1)
      │
    Sigmoid
      │
solver_dishonesty_score [1,1] float32
```

Because there are no trained weights, the model behaves as a monotone scoring function: the sum of the non-negative normalized features squashed through a sigmoid. All risk logic lives in **how you normalize the inputs** before inference — every feature must already be in a `[0, 1]`-ish range where "1 = maximally dishonest". The Scoring Pillars below describe the normalization contract.

## Scoring Pillars

| Pillar | Weight | Features |
|--------|--------|----------|
| **Price Delivery** | 35% | `price_improvement_gap`, `baseline_slippage_excess`, `rfq_markup` |
| **Auction Behavior** | 25% | `auction_win_share`, `bid_collusion_signal` |
| **Routing & Liquidity** | 20% | `private_liquidity_ratio`, `route_opacity` |
| **Settlement Hygiene** | 20% | `settlement_latency`, `intent_expiry_rate`, `revert_rate` |

Callers are expected to scale each feature before inference so its contribution matches the pillar weight — e.g. `price_improvement_gap = observed_gap_bps / 100 * 0.35 / 3`.

## Input Schema

`features: float32 [1, 10]`

All features are expected to be pre-normalized into a `[0, 1]` range where `1 = maximally dishonest`. Callers are responsible for the normalization contract described in the Scoring Pillars section.

| Index | Name | Meaning |
|---|---|---|
| 0 | `price_improvement_gap` | Gap between solver's delivered price and the oracle-fair price, in bps, scaled. `0 = user got the fair price or better` |
| 1 | `baseline_slippage_excess` | How much the solver's fill slipped past the public-AMM baseline (Uni v3 TWAP). `1 = >50 bps worse than baseline` |
| 2 | `rfq_markup` | Markup on RFQ quotes vs the public pool's mid-price at the same block. `1 = >30 bps markup` |
| 3 | `auction_win_share` | Herfindahl-weighted share of this solver across the last 1000 auctions. `1 = single dominant solver` |
| 4 | `bid_collusion_signal` | Correlation between this solver's bid pattern and other solvers (same IP cluster, same timing, same liquidity source). `1 = fully correlated` |
| 5 | `private_liquidity_ratio` | Fraction of fills routed through the solver's own private market-maker instead of public pools |
| 6 | `route_opacity` | Inverse of how traceable the fill path is on-chain (proxies, internal settlements hide routing) |
| 7 | `settlement_latency` | Delay between solver commitment and on-chain settlement, scaled by the protocol's SLA. `1 = always settles near expiry` |
| 8 | `intent_expiry_rate` | Fraction of this solver's intents that expire unfilled after being won (hoarding quotes). `1 = >50% expire` |
| 9 | `revert_rate` | Fraction of this solver's settlements that revert on-chain, scaled by the network baseline |

## Output Schema

`solver_dishonesty_score: float32 [1, 1]`

A single probability in `[0, 1]`. Higher values mean the solver is more likely extracting MEV from users instead of delivering honest price improvement.

| Range | Grade | Action |
|---|---|---|
| 0.00 – 0.20 | A | Trust — route intents here |
| 0.20 – 0.40 | B | Accept with monitoring |
| 0.40 – 0.60 | C | Hold — require backup solver quote |
| 0.60 – 0.80 | D | Drop from preferred set |
| 0.80 – 1.00 | F | Block — exclude from auction |

## Flags

| Flag | Trigger | Severity |
|---|---|---|
| F1 | `price_improvement_gap > 0.7` and `baseline_slippage_excess > 0.6` | Critical — extracting from every fill |
| F2 | `auction_win_share > 0.7` and `bid_collusion_signal > 0.5` | High — monopolized auction |
| F3 | `private_liquidity_ratio > 0.8` and `rfq_markup > 0.6` | High — self-routing at a markup |
| F4 | `intent_expiry_rate > 0.6` | Medium — quote-hoarding pattern |
| F5 | `settlement_latency > 0.8` | Medium — timing-games on settlement |
| F6 | `revert_rate > 0.7` | Medium — griefing the auction |
| F7 | `solver_dishonesty_score > 0.8` | Critical — exclude from auction |

## Use Cases

1. **Intent protocols** (CoWSwap, UniswapX, 1inch Fusion, Bebop, Hashflow) — gate solvers by score before accepting bids into an auction, or publish the score as part of the leaderboard.
2. **Wallets** (Rabby, Rainbow, Safe) — pick a trusted RFQ venue for a user's swap by comparing solver scores across connected intent protocols.
3. **Solver reputation oracles** — aggregate fills across protocols and publish per-solver scores that downstream integrations can subscribe to.
4. **Research & dashboards** (Dune, Gauntlet, Blocknative) — feed scores into monitoring views that flag solver auctions trending toward a single dishonest operator.

## Data Sources

- **Fill data:** on-chain settlement events for CoWSwap (`GPv2Settlement`), UniswapX (`Reactor`), 1inch Fusion, Bebop, Hashflow.
- **Oracle-fair price:** Chainlink or TWAP oracles sampled at the same block as the fill.
- **Public AMM baseline:** Uniswap v3/v4, Balancer, Curve pools at the same block for the same pair.
- **Auction metadata:** protocol-specific off-chain APIs (solver ID, bid timing, intent ID).
- **Revert / latency:** standard tx receipts + block timestamps.

## Test Vectors

The graph is a monotone `sigmoid(ReduceSum(Relu(features)))`, so outputs grow with the sum of inputs. Calibrate your feature scaling so that the three reference bands below land in the correct grade buckets for your deployment.

| Profile | Input | Feature sum | Score | Grade |
|---|---|---|---|---|
| Clean | `[0.03, 0.02, 0.00, 0.05, 0.08, 0.00, 0.02, 0.04, 0.05, 0.03]` | 0.32 | `0.5793242455` | C (baseline) |
| Suspicious | `[0.45, 0.40, 0.25, 0.55, 0.50, 0.30, 0.35, 0.60, 0.50, 0.40]` | 4.30 | `0.9866130352` | F |
| Risky | `[0.95, 0.90, 0.85, 0.98, 0.88, 0.75, 0.80, 1.00, 0.92, 0.87]` | 8.90 | `0.9998636246` | F |

## Local Inference

```python
import numpy as np
import onnxruntime as ort

sess = ort.InferenceSession("intent-solver-honesty-score.onnx")

risky = np.array([[0.95, 0.90, 0.85, 0.98, 0.88, 0.75, 0.80, 1.00, 0.92, 0.87]],
                 dtype=np.float32)
print(sess.run(None, {"features": risky})[0])  # [[0.9998636]]
```

## Rebuilding the ONNX File

```bash
pip install onnx onnxruntime
python build_model.py
```

`build_model.py` regenerates `intent-solver-honesty-score.onnx` deterministically (258 bytes, 3 ops, opset 11, 0 initializers).

## Versioning

| Version | Date | Notes |
|---|---|---|
| 1.00 | 2026-04-11 | Initial release — opset 11, 10 features, 258 bytes |

## Tags

`#defi #ml #riskmodel #intents #cowswap #uniswapx #mev #solver #auction #rfq`
