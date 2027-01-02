# Assignment evidence and verification

University of Mohamed Boudiaf – M’Sila, Data Analysis, first-year Master’s. The brief allows proposed topics with theoretical and practical parts (p. 8, instruction 12). This study follows the exploratory data analysis topic on page 1. The other 27 topics are alternatives.

## Required deliverables on page 7

| Requirement | Where to find it |
|---|---|
| 1. Theoretical report | Theory.pdf, pp. 1–3, including literature, definitions, mathematical methods and eight linked references |
| 2. Original dataset and variables | dataset/asl_landmarks_final.csv, dataset/README.md and license, with acquisition history in Provenance.md |
| 3. Executable notebook | ASL_Analysis.ipynb, ten executed Python cells and explanatory Markdown |
| 4. Preprocessing | Notebook §§1–3, scripts/analysis.py, dataset/static_clean.csv and results/outliers.csv |
| 5. Statistical results | results/ contains descriptive measures, distributions, conditional frequencies, test statistics, two correlation matrices, PCA and validation results |
| 6. Visualizations | figures/01–07 and the notebook, including histogram, boxplots, frequency bars, scatter plot, correlation heatmap, empirical distributions, PCA and confusion matrix |
| 7. Final report | Final_Report.pdf, pp. 1–6, with methodology, discussion, comparisons, limitations and proposed improvements |
| 8. Oral presentation | presentation/ASL_Defense.pptx with speaker notes and Oral_Defense.md with demonstration and rehearsal questions |

## Methods and assessment on pages 6–8

| Grading category | Available points | Evidence |
|---|---:|---|
| Theoretical background | 1 | Theory.pdf links the measurement model to statistics and validation. |
| Description and preprocessing | 1 | §1 checks shape, head, info, describe, variable types and missingness. §2 defines the sample. §3 records outliers. |
| Statistical analysis | 1 | §§2–6 include percentages, location, spread, categorical mode, univariate and bivariate plots, cross-tabulation, Pearson and Spearman correlations, empirical probabilities, a SciPy hypothesis test and multivariate PCA. |
| Python | 2 | The notebook uses pandas, NumPy, SciPy, Matplotlib, Seaborn and scikit-learn. Shared preparation and evaluation functions have automated tests. |
| Visualization and interpretation | 2 | The notebook interprets each exhibit. The final report discusses the effects of aggregation and evaluation choices. |
| Report and oral presentation | 1 | The slide deck covers both parts. Slide 9 and the rehearsal guide support the required live code demonstration. |

These are rubric weights, not an awarded score. Machine learning is an optional extension. The primary study uses real public data and English throughout.

## Verification record

- Downloaded the public source in an independent directory using the revised script. Its SHA-256 matched the archived bytes.
- Executed the notebook three times, including in a clean Python 3.11 environment. All 19 CSV outputs matched byte for byte across runs. The Windows lock records that clean environment. The dependency check passed.
- Ran the training script and loaded the resulting deployment model. The script and notebook produced identical out-of-fold prediction tables. The deployment model has no independent post-fit test.
- All eleven automated tests passed. Tested the detector with a blank frame. Collection and buffer tests use simulated inputs. Actual signing, camera hardware and audible speech remain unverified.
- Reviewed all nine report pages and all ten slide previews. Checked the PowerPoint package for notes and embedded chart data. Native PowerPoint playback remains unverified.

## Administrative items for the presenters

The brief permits at most two students and requires a distinct group topic. Confirm your group and topic availability with the class. The brief gives a submission window of 6 December 2026 through 3 January 2027. The students must present and explain the Python code themselves. No student identities, approval, submission or oral performance are assumed.
