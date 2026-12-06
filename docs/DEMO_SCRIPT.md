# 3-5 minute demo video script

Record the screen of the **deployed** app (public URL visible in the address bar). The timings add up to about 4.5 minutes.

| Time | Page | What to do | What to say |
|---|---|---|---|
| 0:00-0:25 | **Home** | Show KPIs and the two charts | "We predict students' risk of failing from the UCI Student Performance data: 1,044 records from two Portuguese schools. Risk levels come from the official 10/20 pass mark. Everything here is computed from our trained models." Point at the disclaimer. |
| 0:25-0:50 | **Explore the data** | *Grade by attribute* → `failures`; *Risk mix* → `higher` | "Past failures are the strongest early signal: the pass rate drops from 85% to about 30%. Students without higher-education plans pass only 48% of the time." |
| 0:50-1:40 | **Single student** | Early-warning mode → *Start from → A real record from the test set* → apply → Predict. Show probabilities, grade, group, the *Risk explanation* bars. Then switch to Mid-year mode and predict again. | "Early warning uses no grades, so it works on day one. The bars show which inputs push this student's risk up. Once first-period grades exist, the mid-year model is far more accurate: macro-F1 0.84 vs 0.53." |
| 1:40-2:15 | **Batch CSV scoring** | Upload `data/raw/student-mat.csv` (or tick the demo file). Show validation messages, the KPI row, the chart, the download button. | "Schools can score a whole class. Every row is validated; invalid rows are listed with the reason, not silently guessed." *(Optionally upload a CSV with one deliberately wrong value to show the error table.)* |
| 2:15-2:40 | **Student groups** | Table + PCA map + heatmap | "K-Means on behaviour only, without grades, finds four groups. The *Disengaged* group has 52% High risk vs 15% for the *Focused mainstream*." |
| 2:40-3:00 | **Model performance** | Model comparison and Error analysis tabs | "We compared a baseline with six classifiers using grouped cross-validation and tuned four. Most missed students had no prior failure: early prediction has real limits." |
| 3:00-3:50 | **What-if simulator** | *Guided scenarios* → open **E** in mid-year mode (G2 12 → 7: Medium → High); open **C** (support: unchanged). *Decision threshold* tab: move the slider to 0.30. | "The simulator re-runs the real models. A drop in the second-period grade flips the student to High risk. Adding school support does not lower the risk because, in the data, support is given to students who already struggle. Predictions are not causation. Lowering the flag threshold to 0.30 raises recall from 54% to 65%." |
| 3:50-4:30 | **AI assistant** | Click two example questions; open *Evidence*; run the **Verify** tab | "The assistant answers only through tools that compute from our data and models; each answer shows its evidence. The verification checks 19 facts against pandas on the raw files: 19 out of 19 match." |
| 4:30-4:40 | – | – | "Code, notebooks, report and setup instructions are in our GitHub repository." |

Tips: use 1080p, zoom the browser to 90%, close other tabs, and do a dry run first so the free app is awake.
