# DECISIONS.md - judgment calls, why, and effect

| # | What I saw | Options | Chose | Why | Effect |
|---|---|---|---|---|---|
| 1 | Negative units (491 rows), revenue also negative | drop; set missing; treat as returns; absolute value | absolute value | magnitudes match normal orders; sign flip is a common ERP slip | rows kept; logged as `Negative units` |
| 2 | 498 rows with price ratio 0.89, only Europe x Direct OEM x Q1 2022 | leave; drop; convert | convert (/0.89) for price and revenue | specific pattern = currency booking error | revenue and unit-recovery correct for those rows |
| 3 | Zero price on rows with units | drop; leave | price := list price | rule 4: price is per SKU and period | revenue = units x price holds |
| 4 | Units x price != revenue | trust units; trust revenue | decide per row by comparing with series level | the wrong field is the one far from normal | 368 unit fixes, 425 revenue fixes |
| 5 | "-" / blank units with price 0 and revenue 0 | NaN; 0 | 0 (no order) | rule 3 and the data pattern for no-order rows | no false gaps |
| 6 | Units and revenue both missing | 0; drop; impute | keep NaN, impute only for modelling | rule 3: missing is not zero | 332 rows kept as unknown |
| 7 | Date 2062 on 30 rows | drop; trust Date | use Year/Month | date was after the row's load time | rows saved |
| 8 | Missing Region (942) | drop; guess | infer from SKU+Customer+Channel when unique | series are unique per key | rows saved, none ambiguous |
| 9 | Train disagreed with stockout file (India 2021) | trust train; trust file | file's Shipped_Units | problem statement says so; train showed ~10% | 42 rows fixed |
| 10 | PMP-004 business unit contradicted its family | trust master; use family majority | family majority | all 524 transactions agreed with the family | master error logged |
| 11 | Stockout file incomplete | ignore; estimate | demand = requested (listed); estimate unlisted in the shortage window | forecast target is unconstrained demand | ELA +49% (2021), +35% (2022) |
| 12 | Spikes | delete; keep; cap | cap one-offs >= 3x baseline; keep moderate spikes | real but unpredictable vs ordinary noise | 560 one-offs capped |
| 13 | Nov-Dec 2022 spike, Jan-Feb dip | delete; model | model with flags | real pull-forward behaviour | learned, not removed |
| 14 | Target scale differs by SKU | raw units; log; ratio | ratio to trailing 12-month mean | one model for all sizes | stable training |
| 15 | WAPE objective | L2; Huber; Tweedie; L1 | L1 | median minimises absolute error | best of 5 objectives |
| 16 | Many models | one model; many | compare 16 variants, tune top 3, ensemble top 2 | defend the choice with evidence | ensemble 0.2855 pooled vs 0.2860 best single |
| 17 | 16 series with 8+ zero months | forecast as usual; zero | zero | far longer than any ordering cycle (max 3 months) | avoids large over-forecast |
| 18 | Launch with no history | zero; family average; predecessor ramp | predecessor ramp from 6 past pairs | uses real replacement behaviour | P10/P90 = 0.5x/1.8x |
| 19 | Orion NA shutdown Jul-Aug 2027 | ignore; assume | x0.15 | only analogue (Nexon strike, measured 0.145) | **assumption**, adjustable |
| 20 | Hierarchy | independent levels; reconcile | bottom-up | adds up exactly; aggregate accuracy is high (0.052 at total) | no extra model needed |
