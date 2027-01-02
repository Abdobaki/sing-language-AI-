# Oral defense guide

## Opening

“Can we distinguish similar ASL letters from hand coordinates, and how much does our test design change the answer? I studied 1,846 poses from a public dataset. I will show why two fingertip positions together reveal more than one position alone, then demonstrate how I checked for leakage.”

## Suggested seven-minute delivery

| Time | Slides | Explain and demonstrate |
|---|---|---|
| 0:00–1:00 | 1–2 | Show the unmodified public CSV. Define one observation. Explain the 357 exclusions and why the historical file cannot support claims. |
| 1:00–2:00 | 3 | Compare a pooled histogram with the letter-specific boxplots. Explain the unusual values for L. |
| 2:00–3:15 | 4–5 | Contrast U and V using normalized finger separation. Point out the counterexample R. Open the scatter plot and explain the two correlations. |
| 3:15–4:00 | 6 | Explain standardization, the 69.80% two-dimensional view and the omitted variation. |
| 4:00–5:15 | 7–8 | Compare five-fold predictions. Show the 466 shared test cases and the two directions of U/V confusion. |
| 5:15–6:40 | 9 | Run the short Python demonstration below. |
| 6:40–7:00 | 10 | State the limits and propose a holdout by signer. |

## Live Python demonstration

Start the notebook from the repository root. Run the setup, source inspection and preparation cells. Explain what each line computes. Run the gap comparison, then the grouped evaluation. If time is short, use the saved predictions for the last check in a new cell after setup.

```python
print(raw.shape, clean.shape)
print(clean[["x0", "y0", "z0"]].nunique())
print(clean.groupby("label").y8.median().loc[["U", "V"]])
pred = pd.read_csv(tables / "predictions.csv")
print(pred.groupby("group").grouped_fold.nunique().max())
print((pred.label == pred.grouped_prediction).mean())
print(pd.crosstab(pred.label, pred.grouped_prediction).loc[["U","V"], ["U","V"]])
```

The first pair of shapes should be (2203, 64) and (1846, 64). Each wrist column has one distinct value. The maximum fold count per group is one. Read the confusion matrix by row. The two-column extract omits other predicted letters, so its row sums need not be 90.

## Questions to rehearse

**Why did you change datasets?** The original link returned a permission error and Git excluded the file. I documented a separate public version, verified its checksum and repeated every calculation from its raw records.

**Did you establish why 480 duplicates occurred?** No. The description concerns an unavailable file. The code can append samples but contains no vowel-specific duplication. Without the records and their history I cannot attribute a cause.

**Why were there no constant columns in the original public file?** The wrist had an image position. Subtracting the wrist makes its three new coordinates exactly zero. Constant columns have zero variance and undefined correlation.

**How do mean, median and mode differ here?** The y8 mean is −0.979 and its median is −0.932. Every y8 value is unique, while F is the most common label. The median is less sensitive to extreme values.

**Why keep the outliers?** A global fence flags many legitimate L poses. Removing every flagged observation would discard 973 poses. I retained them, recorded the flags and would inspect source images if available.

**What is the main bivariate finding?** The median U/V gap differs by about 0.167 normalized units. U and V have similar y8 medians. The paired coordinates carry information that one vertical value misses.

**What does the p-value mean?** Under equal distributions and independence it measures how unusual a statistic at least this extreme would be. The 98.90% pairwise ordering is an effect estimate. Unknown dependence and exploratory selection limit population inference.

**Why are Pearson and Spearman different?** Pearson uses the values and Spearman their ranks. Clusters or extremes can change one more than the other. Neither proves that one joint causes another to move.

**Does PCA accuracy equal 69.80%?** That percentage is the variance retained by two components. No classification takes place in PCA here.

**Can leakage exist without duplicate rows?** Closely related frames can occur on both sides of a row split. Geometric grouping prevents overlap under our chosen definition. Unobserved signer overlap may remain.

**Why 0.02?** It is a working tolerance in normalized RMS units. Repeating the analysis at 0.01 and 0.025 shows the sensitivity of the result. A larger value also makes class balance more difficult.

**Why did the forest still confuse U and V?** Separate feature splits can miss the relative position of two points. The study did not train on the derived gap. Its potential benefit needs an independent test.

**Is the thresholded accuracy 96.23% the main result?** It applies only to 1,431 accepted predictions. The application withheld 415 under this simulated rule. The pooled grouped accuracy on all poses was 88.14%.

**Why fit the final model on all records?** It supports the demonstration after evaluation. Its training predictions never serve as test results.

**Can the application translate ASL?** It recognizes a limited set of static fingerspelled letters. Motion, facial expression, grammar, camera variation and unseen signers require separate study.
