# Source and duplicate investigation

## What the repository establishes

We reviewed all 14 tracked files at 36ac6cd and the nine commits reachable from the fork's original main branch. No CSV, model weights or archive occurred in that history. The inherited .gitignore excludes data/ and models/. No release or alternative branch supplied a historical CSV. The old commit message reporting 98.9% provides no test records or proof of the split.

Running the inherited downloader with KaggleHub returned HTTP 403 for [gksv12/asl-gesture-dataset-using-media-pipe](https://www.kaggle.com/datasets/gksv12/asl-gesture-dataset-using-media-pipe). The public file with a similar title has different dimensions, labels and feature distributions. We kept it separate. We cannot tell whether the old source required permission or had been removed.

The inherited collector appends a sample on a save keypress. Repeated saves or copied batches could create repeated observations. The downloader renamed columns and rewrote a CSV without normalizing coordinates. The trainer used stratified row splitting without a duplicate audit. No tracked code explicitly duplicates vowels, performs oversampling or stores capture lineage. After the hand detector began returning a list of hands, the collector still expected a single hand. This interface failure prevents valid capture and does not explain historical duplication.

## What remains unverified

The project owner reported 2,743 observations with 480 extra copies confined to A, E, I, O and U. These numbers would imply 2,263 distinct rows if they count extra exact copies. They have not been verified. Repeated capture, data concatenation and intentional rebalancing are possible explanations. Vowel concentration alone cannot identify the cause. We did not add rows to recreate those counts.

## Checks on the substitute

The full public file has 2,203 distinct feature vectors. The 1,846 selected rows remain distinct after normalization. The empty duplicate ledger includes its header so zero matches can be checked. The 80/20 exact-match check uses all 28 public labels for the audit only. The 24-letter evaluation has its own folds. At radius 0.02, 466 random-fold predictions share a geometric group with training examples. Similarity can reflect a shared class or alignment rather than repeated capture.

## If the original becomes available

Keep an untouched copy outside the collection path. From the repository root run the following with the actual path.

```bash
python scripts/train_model.py --csv path/to/landmarks.csv --evaluate-only
```

The command assumes the application's normalized schema. Add `--raw` only for unnormalized MediaPipe triples. Inspect data/local_audit/duplicate_rows.csv for original positions, repeated blocks, row gaps, first occurrences and extra copies. Compare gaps and multiplicities with source batches or capture logs. The script checks the inherited split, removes normalized exact copies before evaluation and rejects contradictory labels. The CSV remains untouched. If only a few independent shapes remain in a class, collect more examples before drawing conclusions. Use explicit signer/session holdouts if those identifiers become available.
