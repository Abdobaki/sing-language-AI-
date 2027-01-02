# Public dataset and variable dictionary

JaisuryaPrabu, [ASL Gesture Dataset Using Media Pipe](https://www.kaggle.com/datasets/jaisuryaprabu/sign-language-landmarks), Kaggle dataset 6827181, version 1, released 9 March 2025. The publisher describes images or video frames aggregated from open sources and processed with MediaPipe. The identities of the contributing datasets, people and sessions are unavailable in the CSV. This source is independent of the missing historical file.

## Files and license

- `asl_landmarks_final.csv` contains the publisher's unchanged 2,675,025 bytes. SHA-256 is `7d24de98ce514c7e0a4b1088da29b03a443777c2c0c49532740422cc1ddd357d`.
- `static_clean.csv` is a modified derivative. This project selects static letters, orders coordinates, subtracts the wrist, scales by wrist-to-middle-tip length and checks duplicate vectors. It preserves source order. The notebook recreates it without editing the raw file.
- Kaggle lists Apache License 2.0 for the data. See [the license](LICENSE-2.0.txt). Keep this credit and modification notice with copies. The code has separate terms.

## Columns

One record represents a hand pose. The 63 continuous columns follow the order x0, y0, z0, ..., x20, y20, z20. The nominal target `label` follows them. In the public file x and y correspond to horizontal and vertical image coordinates relative to width and height. Larger y is lower on the image. The z coordinate estimates depth relative to the wrist, with smaller values closer to the camera. The three axes are not calibrated metric distances. See [MediaPipe Hand Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker/python).

| Index | Anatomy in ascending index order |
|---|---|
| 0 | Wrist |
| 1–4 | Thumb base, knuckle, interphalangeal joint, tip |
| 5–8 | Index knuckle, proximal joint, distal joint, tip |
| 9–12 | Middle knuckle, proximal joint, distal joint, tip |
| 13–16 | Ring knuckle, proximal joint, distal joint, tip |
| 17–20 | Little finger knuckle, proximal joint, distal joint, tip |

The source contains A through Z, del and space. J and Z require motion, while del and space are control actions. The cleaned sample retains A–I and K–Y. Values in this sample are dimensionless wrist-relative coordinates. The three wrist columns are zero. The fitted variance filter drops them internally. No raw feature is constant.

In results/predictions.csv and results/outliers.csv, source_row counts data records from one, excluding the header. The predictions file identifies the corresponding cleaned rows in the same order. Group numbers are connected components, never participant identities.
