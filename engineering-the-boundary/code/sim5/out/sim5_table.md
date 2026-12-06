| Quantity | Result (paired, 95% CI; runs lower / n; Wilcoxon p) |
|---|---|
| First 16 runs, BE vs FB | -15.14% |
| First 16 runs, BE vs PA | -9.50% |
| First 16 runs: max abs. net difference vs stored results/thermal_results.json (sim5_run.py) | 0.0129 |
| BE vs FB, net cost (50) | -13.6 ± 4.8% (39/50, p=2e-06) |
| BE vs PA, net cost (50) | -5.7 ± 5.6% (34/50, p=0.03) |
| PA vs FB, net cost (50) | -8.0 ± 1.7% (46/50, p=3e-10) |
| Comfort band, BE / FB | 64.1% / 59.4% |
| BE moves per run | 32.3 |
| Heater energy Σu², BE vs FB | -10.1 ± 1.6% (48/50, p=2e-14) |
| Heater energy, PA vs FB | +2.9 ± 0.7% (3/50, p=2e-10) |
| Open-loop gap, BE vs FB | -5.7 ± 4.5% (30/50, p=0.03) |
| Closed-loop gap, BE vs FB | -11.0 ± 3.4% (41/50, p=5e-08) |
| BEO vs BE | +11.9 ± 5.9% (13/50, p=8e-05) |
| BEI (β=0.001) vs FB (30) | -14.7 ± 5.0% (26/30, p=1e-05) |
| BEI (β=0.001) vs BE (30) | +2.4 ± 5.1% (14/30, p=0.3) |
| BEI (default β) vs BE (30) | +11.0 ± 5.6% (9/30, p=0.001) |
| [variant] BEI-closed-loop copy (β=0.001) vs FB | -5.9 ± 7.1% (22/30, p=0.06) |
| Shields-only vs FB | -26.4 ± 2.1% (50/50, p=2e-15) |
| Shields-only vs full BE | -12.8 ± 3.2% (41/50, p=7e-10) |
| Ports-only vs FB | -1.2 ± 4.3% (25/50, p=0.8) |
| Local search: layouts evaluated / pilot change | 445 / -20.2% |
| FB opt vs FB (test, 50) | -11.4 ± 2.9% (42/50, p=1e-09) |
| BE vs FB opt (50) | -1.8 ± 5.7% (29/50, p=0.3) |
| β ∈ {0.002,…,0.010}: BE vs FB range (30) | -16.9% to -13.2% (max p=4e-05) |
| ρ from (0.60,0.45) to (0.90,0.75): range (30) | -20.3% to -15.3% (max p=2e-06) |
| Default β, same 30 worlds | -15.5 ± 5.8% (24/30, p=3e-05) |
| Sweep τ=3000, κ=0.5 | -9.6 ± 7.1% (17/24, p=0.02) |
| Sweep τ=3000, κ=4.0 | -7.1 ± 9.6% (16/24, p=0.1) |
| Sweep τ=3000, κ=32.0 | -9.1 ± 5.3% (18/24, p=0.001) |
| Sweep τ=300, κ=0.5 | -19.5 ± 5.8% (23/24, p=8e-05) |
| Sweep τ=100, κ=4 | +8.0 ± 6.0% (5/24, p=0.02) |
| Sweep κ=32 (all τ): change and moves per run | τ=100: +0.0% (0.0 mv), τ=300: +2.4% (0.9 mv), τ=1000: -2.3% (4.8 mv), τ=3000: -9.1% (7.7 mv) |
| Fixed tenure H=400: worst cell | +36.9 ± 11.2% at tau=100,kappa=4.0; τ=100,κ=4: +36.9% |
| Occam \|Ω\|=128: mean delay; FA rate (8 runs) | 80 (67–95), 80 excl. 0.0% missed; FA 0.24; net 0.182 |
| Occam \|Ω\|=1012: mean delay; FA rate (8 runs) | 84 (69–101), 84 excl. 0.0% missed; FA 0.24; net 0.191 |
| Occam \|Ω\|=10^12: mean delay; FA rate (8 runs) | 151 (119–189), 136 excl. 1.8% missed; FA 0.15; net 0.183 |
