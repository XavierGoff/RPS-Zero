# Vision v2 results

- Run: 2026-11-22 23:36, Python 3.13.9 at ~\anaconda3\python.exe (Anaconda/conda); numpy 2.3.5, scikit-image 0.25.2, scikit-learn 1.7.2, matplotlib 3.10.6
- Data: 76 clips (p01 16, p02 20, p03 20, p05 20); rock 18, paper 19, scissors 20, idle 19; 57 throw clips
- Frames: every 20 ms, SHOOT -0.5 to +0.9 s; features per frame: baseline 5940, a) equalised 5940, b) diff 5940, c) stacked diff 17820
- Leave one person out; 3-class = throw clips, idle ignored (chance 33%); 4-class = all clips (chance 25%)
- Took 168 s

## 1. Learning curve: baseline HOG + LR, 3-class accuracy

All test clips pooled over every (test person, training set) run; range over runs in brackets.

| Training window | 1 person (12 runs) | 2 people (12 runs) | 3 people (4 runs) |
|---|---|---|---|
| +0.2-0.7 s | 37% (7%-60%) | 45% (27%-60%) | 47% (40%-53%) |
| +0.4-0.9 s | 42% (33%-58%) | 47% (27%-75%) | 44% (27%-58%) |
| +0.6-0.9 s | 42% (33%-50%) | 45% (13%-75%) | 47% (27%-60%) |

## 2. Feature variants: accuracy per training window (95% CI)

| Variant | Window | 3-class (57 throw clips) | vs baseline, points (95% CI) | 4-class (76 clips) | Leak check 3-class / 4-class |
|---|---|---|---|---|---|
| baseline | +0.2-0.7 s | 27/57 = 47% (35%-60%) | - | 22/76 = 29% (20%-40%) | 29% / 24% |
| baseline | +0.4-0.9 s | 25/57 = 44% (32%-57%) | - | 22/76 = 29% (20%-40%) | 31% / 25% |
| baseline | +0.6-0.9 s | 27/57 = 47% (35%-60%) | - | 23/76 = 30% (21%-41%) | 36% / 25% |
| a) equalised | +0.2-0.7 s | 26/57 = 46% (33%-58%) | -1.8 (-8.8 to +5.3) | 20/76 = 26% (18%-37%) | 30% / 24% |
| a) equalised | +0.4-0.9 s | 29/57 = 51% (38%-63%) | +7.0 (-1.8 to +17.5) | 22/76 = 29% (20%-40%) | 27% / 22% |
| a) equalised | +0.6-0.9 s | 26/57 = 46% (33%-58%) | -1.8 (-12.3 to +8.8) | 25/76 = 33% (23%-44%) | 36% / 27% |
| b) diff | +0.2-0.7 s | 23/57 = 40% (29%-53%) | -7.0 (-22.8 to +10.5) | 22/76 = 29% (20%-40%) | 29% / 25% |
| b) diff | +0.4-0.9 s | 19/57 = 33% (22%-46%) | -10.5 (-26.3 to +7.0) | 17/76 = 22% (14%-33%) | 29% / 24% |
| b) diff | +0.6-0.9 s | 20/57 = 35% (24%-48%) | -12.3 (-28.1 to +3.5) | 18/76 = 24% (16%-34%) | 32% / 27% |
| c) stacked diff | +0.2-0.7 s | 21/57 = 37% (26%-50%) | -10.5 (-24.6 to +3.5) | 22/76 = 29% (20%-40%) | 31% / 26% |
| c) stacked diff | +0.4-0.9 s | 22/57 = 39% (27%-52%) | -5.3 (-21.1 to +10.5) | 19/76 = 25% (17%-36%) | 29% / 22% |
| c) stacked diff | +0.6-0.9 s | 22/57 = 39% (27%-52%) | -8.8 (-26.3 to +8.8) | 18/76 = 24% (16%-34%) | 31% / 26% |

3-class gain over the baseline, mean of the 3 windows (points): a) equalised +1.2, b) diff -9.9, c) stacked diff -8.2

Accuracy over time: accuracy_over_time.png, accuracy_over_time.csv

## 3. Small CNN

Rule: only if a variant's mean 3-class gain > +10.0 points. Best: a) equalised +1.2 points -> skipped.
