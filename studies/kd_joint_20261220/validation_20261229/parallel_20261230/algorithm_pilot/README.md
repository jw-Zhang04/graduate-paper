# Local GPU source-side student-aware rival residual pilot — result receipt

2026-12-30. Completed 144 paired formal CNN endpoints (64,800 AdamW updates) and 18 internal CE OOF endpoints (8,100 updates), no outer fold0 or new dataset. Three source-only paired datasets AICOS16/MOT18/WISDM36 = 70 people/28,326 genuine paired windows. 1,120 formal person×arm×seed rows. Each formal model width1,450 steps×48, same per-seed augmentation/weights/initialization. Shared inner OOF seed 37100; only student seed varies, conditional intervals do not incorporate independent OOF training.

All 144 formal weight/target hashes independently compared against recipes; all 162 formal+auxiliary weight forward replays on CPU match GPU argmax exactly (max absolute logit differences AICOS 5.4240e−6, MOT/WISDM 4.7684e−6). 18 actual presentation recipe files and 9 OOF source-only target files retained. 18×8 target audit records, maximum 3/6 RMS difference exactly zero at CSV precision and group column drift for P3-anchored arms 1.8943e−16. First launch stopped at group-column check (no formal models trained or predictions inspected); numeric treatment of cancellation RMS <1e−12 recorded in TECHNICAL_CORRECTION.md, prior source SHA and initial failure logs preserved. No changes to prior study.

## Primary paired F1 contrast (pp; within-library person resample, equal-library)

| Contrast | mean | 95% description CI | positive/zero/negative people |
|---|---:|---|---|
| Match6−P3 | −0.257 | [−.838,+.280] | 32/1/37 |
| Match6−Shuffle6 | −0.531 | [−1.200,+.115] | 32/2/36 |
| Match3−Shuffle3 | −0.051 | [−.458,+.345] | 37/1/32 |
| (Match6−Shuffle6)−(Match3−Shuffle3) | −0.479 | [−1.241,+.292] | 30/1/39 |
| Match6−Match3 | −0.074 | [−.690,+.413] | — |

Match6−P3 per seed −.487/−.028 pp; Match6−Shuffle6 −.975/−.087 pp and all three library directions negative (−1.030/−.128/−.435). Axis alignment interaction per seed −1.183/+0.225. Original two main contrasts not better than anchor/shuffle; no support for claimed improvement. Main F1 means LS10 79.453, P3 79.134, P6 78.899, Match3 78.951, Match6 78.877, Shuffle3 79.003, Shuffle6 79.408, StudentOnly 78.449. Match6−LS10 raw NLL −.02988 [−.04319,−.01857], F1−.576 [−1.248,.064]; probability effects not direct decision gains.

Match6−P3 full accuracy −.312 pp (corrected1.540, damaged1.851); P3-fixed competition pair binary−.140, other-class error state O+.172 [+.098,+.255]; NLL2−.00223 and NLL-other+.00231 [+.00073,+.00406], overall NLL+.000082. Match6−Shuffle6 corrected1.415 vs damaged1.891 pp, net acc−.476; O−.050 crosses zero. All behavior measures posttraining diagnostics, not parameter selection or causal inference beyond given intervention.

Shared signed target perturbation is tiny: mean RMS by library AICOS .003066, MOT .002156, WISDM .003450; TV approximately .0010–.0019. Match6 mean mass change to original OOF rival +.000598, +.000173, +.000463, nonuniform positive sign. This is NOT strict risk decrement; CE gradient reduction toward wrong class is expected for positive mass. Student-only centered rival direction has zero support for single-rival groups (~41.4%,19.4%,32.2%), effective total RMS lower; it is not an equally strong optimized negative-decrement control. Single-rival groups can have nonzero teacher amplitude variation, but mean decrement forced zero under original strict person×action column matching. All failure and low-dose cases included.

Source raw reconstruction, local plan before model results, exact run settings and correction hashes included. Current conditional prior averages per-window nontrue teacher probability distributions in person×action weight, not the old cloud teacher aggregation; 450x48 width1 physical paired evaluation not prior 25K/1200 or old classification evaluation. No main algorithm selection based on this pilot. Files: PROTOCOL.md, pilot.py/initial copy, SOURCE_SHA256.csv, target_audit.csv, person_scores.csv, levels.csv, paired_diagnostics_person.csv, paired_diagnostics.csv, contrasts.csv, replay_qa.csv and run weights/recipe/logits. Keep unique new model weights for reproducibility, no copy of old weights/raw signals.
