# Sign Language AI

A Python data analysis mini-project on **24 static letters of American Sign Language**, with an optional OpenCV, MediaPipe and Random Forest webcam demonstration. The main question is how hand geometry varies across letters and how evaluation changes when similar poses stay together.

## Start here

1. Read the [theoretical report](reports/Theory.pdf) and [final report](reports/Final_Report.pdf).
2. Open the [executed Jupyter notebook](ASL_Analysis.ipynb). Its 10 code cells recreate the cleaned data, [19 statistical tables](results/) and [seven figures](figures/).
3. Present the [PowerPoint](presentation/ASL_Defense.pptx) with its speaker notes. The [oral guide](presentation/Oral_Defense.md) includes a live demonstration and practice questions.
4. See the [assignment checklist](reports/Assessment.md), [data dictionary](dataset/README.md) and [source investigation](reports/Provenance.md).

## Data and findings

The historical project CSV was absent from Git. Its Kaggle link returned HTTP 403. The study uses a separate [public dataset by JaisuryaPrabu](https://www.kaggle.com/datasets/jaisuryaprabu/sign-language-landmarks), version 1. The original public [CSV](dataset/asl_landmarks_final.csv) contains 2,203 rows and 28 labels. The [prepared CSV](dataset/static_clean.csv) contains 1,846 distinct poses, 63 normalized coordinates and the nominal label. Three wrist features become constant. The earlier claim of 480 repeated vowel rows remains unverified and does not apply to this sample.

| Five-fold method | Accuracy | Balanced accuracy | Macro F1 |
|---|---:|---:|---:|
| Most common training letter, grouped folds | 1.14% | 0.97% | 0.0017 |
| Random stratification | 95.45% | 95.02% | 0.9508 |
| Similar poses kept together, RMS radius 0.02 | 88.14% | 88.74% | 0.8910 |

Random folds shared geometric groups with training examples for 466 test records. The grouped evaluation had zero such overlaps at the selected radius. No signer or session identifiers are available. The scores describe this sample only. [Sensitivity results](results/sensitivity.csv) show the effect of changing the radius.

## Run the study

The tested environment was 64-bit Python 3.11 on Windows. From the repository root, use a fresh environment. A short folder name helps on Windows.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements-windows.lock
python -m pip check
python -m unittest discover -s tests -v
python -m notebook ASL_Analysis.ipynb
```

For other platforms, activate the appropriate environment and install `requirements.txt` instead of the Windows lock. Use only the provided OpenCV distribution, which also satisfies MediaPipe. In Jupyter select **Restart Kernel and Run All Cells**. The notebook reads the included data offline and replaces only derived tables, figures and the cleaned public CSV. To execute without a browser and check the saved analysis, run

```bash
python -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=420 ASL_Analysis.ipynb
python scripts/verify_results.py
```

The fixed parameters are seed 42, 100 trees, five folds and grouping radii 0.01, 0.02 and 0.025. PCA and the exploratory fingertip gap stay outside the model. Exact numerical equality may vary across library versions or architectures.

## Run the application

```bash
python scripts/train_model.py --public
python main.py
```

Training first evaluates held-out poses, then fits all available public static poses for deployment. It writes a new `models/sign_model.pkl`. Use `--model models/another.pkl` to preserve an existing fit, or `--evaluate-only` to skip saving. Load only trusted local model files. Models and private data are excluded from Git. The first camera run downloads the official hand landmarker model if missing. A webcam and a working local speech backend are needed for the full demo.

Hold a letter steady for about 0.8 seconds. Below 0.65 confidence the app displays a question mark. Hide the hand for two seconds to finish a word. Cross both hands for the delete gesture. Press **q** to quit. The app does not interpret continuous ASL. Camera orientation, signer variation, gesture timing and speech output need live checks.

## Collection and other sources

```bash
python scripts/collect_data.py --label A
python scripts/train_model.py
python scripts/collect_sequences.py --word Hello
```

Press **s** to save a pose or start a 30-frame sequence, and **q** to exit. The pose collector appends to `data/landmarks.csv`. Keep historical datasets separate from active collection. Training without flags prefers that local file and otherwise uses the public study. Collect multiple examples from at least two classes. Five-fold evaluation needs at least five examples per class and enough independent groups. Sequences remain an experimental data collection feature.

- `python scripts/download_dataset.py` checks the packaged public CSV or downloads its pinned version when missing.
- `python scripts/download_dataset.py --legacy` retries the inherited source into `data/legacy_download.csv` without touching the public file. Access may require the dataset owner.
- `python scripts/train_model.py --csv path/to/file.csv --evaluate-only` audits normalized application data. Add `--raw` for unnormalized MediaPipe coordinates and `--static-only` to select the 24 static letters. See [the audit](reports/Provenance.md) for details.

## Attribution and license

Original project by **Abdelbaki Nasri** ([Abdobaki/sing-language-AI-](https://github.com/Abdobaki/sing-language-AI-)). This academic extension builds on commit 36ac6cd in [redmoh1's fork](https://github.com/redmoh1/sing-language-AI-) on branch `data-analysis`. The original README identifies the code as **MIT License**. The inherited tree has no separate license file. This extension preserves that declaration. The public CSV and modified derivative carry separate [Apache 2.0 terms](dataset/LICENSE-2.0.txt).
