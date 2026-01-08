# Latest Scoring Logic (Phase 2 v2)

This document summarizes the current scoring (points allocation) logic used by the Phase 2 evaluator. Source: `simulation_tool/src/ph2_evaluate_v2.py`.

## Overview
- Combined score: 0-100 points.
- Two components, each scaled to 50 points:
  - New Core Growth (economic growth focus)
  - Literature Compliance (policy plausibility based on prior studies)

Note: The evaluator computes additional diagnostics (Tokyo share change, multi-polarization, cost-benefit), but they do not affect the combined score.

## Combined Score Formula
```
Combined Score = New Core Growth Score (0-50) + Literature Compliance Score (0-50)
```

### New Core Growth (0-50)
1) Compute the New Core Growth Index:
   - For Tokyo and all candidate cities, compute GDP growth ratios: `final_gdp / initial_gdp`.
   - Take the mean of these ratios.
2) Convert to score:
```
New Core Growth Score = min(1.0, New Core Growth Index / 5.0) * 50
```
- Interpretation: a 5x average GDP growth yields the full 50 points; growth above 5x is capped.

### Literature Compliance (0-50)
1) Compute the literature compliance score (0-30) as the sum of five sub-scores.
2) Scale to 0-50:
```
Literature Compliance Score = (Literature Compliance / 30.0) * 50
```

#### Sub-scores (total 30 points)
1) Agglomeration Quality (0-10)
   - For each selected city:
     - Population >= 5,000,000: +5
     - Population >= 3,000,000: +3
     - Otherwise: +1
   - Capped at 10 points.

2) Firm Dispersion (0-5)
   - Based on Tokyo's firm share change (final - initial):
     - <= -0.05: +5
     - <= -0.02: +3
     - Otherwise: +1

3) Human Capital Investment (0-5)
   - For each selected city, if `universities` increase vs. initial: +2.5
   - Capped at 5 points.

4) Bidirectional Mobility (0-5)
   - For each selected city, if population share increases vs. initial: +2.5
   - Capped at 5 points.

5) Policy Continuity (0-5)
   - Use annual samples of cumulative policy cost (every 12 steps).
   - Compute variance of annual cost increments:
     - Variance < 0.001: +5
     - Variance < 0.01: +3
     - Otherwise: +1

## Non-scoring Diagnostics (computed but not used in the combined score)
- Tokyo population share change
- Multi-polarization index (combined share of selected cities)
- GDP per-capita growth rate (annualized)
- Policy cost (trillion yen) and cost-benefit ratio

## Phase Notes
- Phase 2a uses this fixed evaluator.
- Phase 2b allows the evaluation logic to evolve, but the baseline logic above is the current reference implementation.
