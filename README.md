# CMI - Detect Behavior with Sensor Data

Solution for the [CMI - Detect Behavior with Sensor Data](https://www.kaggle.com/competitions/cmi-detect-behavior-with-sensor-data) Kaggle competition.

The project classifies body-focused repetitive behaviors (BFRBs), such as hair pulling and skin pinching, from wrist-worn sensor data. It combines inertial measurement unit (IMU), thermopile, Time-of-Flight (ToF), and demographic features in a phase-aware temporal model. Separate full-sensor and IMU-only ensembles allow inference to continue when thermal and ToF measurements are unavailable.

## Result

- **Public leaderboard score:** 0.847714
- **Private leaderboard score:** 0.857878
- **Validation:** Five-fold stratified, subject-grouped cross-validation

See [`Report.pdf`](Behavior_Detection_Report.pdf) for the full methodology, exploratory analysis, ablation study, and discussion.

## Team

The methodology, report, and presentation video were completed by a group of five as part of Group 31’s project for SC4000 Machine Learning.

## Model overview

The final system includes:

- physics-aware IMU preprocessing, including handedness normalization, quaternion correction, gravity compensation, jerk, angular motion, and short-memory velocity features;
- sensor-specific encoders for IMU, thermal, and five 8 x 8 ToF grids;
- demographic conditioning using age, sex, handedness, height, and arm measurements;
- a global Conformer path for long-range temporal context;
- a local gated, dilated-convolution path for short and repeated movements;
- learned fusion of the global and local temporal representations;
- four-phase frame prediction and 16 soft phase-progress tokens;
- gesture-specific queries for the eight target behaviors; and
- multi-task heads for targetness, fine-grained behavior, phase, region, action, orientation, and joint context.

The competition metric is the mean of binary target/non-target F1 and nine-class macro F1. The model tunes its targetness threshold and prediction blend from out-of-fold predictions.

## Repository contents

| File                                                         | Description                                                                                               |
| ------------------------------------------------------------ | --------------------------------------------------------------------------------------------------------- |
| [`phase_query_sensor_model.py`](phase_query_sensor_model.py) | Preprocessing, model architecture, cross-validation training, calibration, diagnostics, and model export. |
| [`kaggle_submission.py`](kaggle_submission.py)               | Kaggle inference server with automatic full-sensor/IMU-only routing and ensemble prediction.              |
| [`notebook-training.ipynb`](notebook-training.ipynb)         | Kaggle notebook that trains both five-fold model bundles.                                                 |
| [`notebook-submission.ipynb`](notebook-submission.ipynb)     | Kaggle notebook that locates the trained bundles and creates `submission.parquet`.                        |
| [`requirements.txt`](requirements.txt)                       | Python packages required for training, notebooks, and Parquet output.                                     |
| [`Report.pdf`](Behavior_Detection_Report.pdf)                                   | Project report with EDA, preprocessing, architecture, results, and references.                            |

## Data

Download or attach the competition data from Kaggle. The training script expects:

```text
<data-dir>/
|-- train.csv
`-- train_demographics.csv
```

The Kaggle inference server additionally reads `test.csv` and `test_demographics.csv`. Competition data and trained model bundles are not stored in this repository.

## Requirements

- Python 3.10+
- PyTorch
- NumPy
- pandas
- SciPy
- scikit-learn
- Jupyter (for the notebooks)
- PyArrow (to inspect Parquet submissions)

Install the core local dependencies with:

```bash
python -m pip install -r requirements.txt
```

A CUDA-capable GPU is strongly recommended for full five-fold training. Kaggle submission inference also requires the competition-provided `kaggle_evaluation` package, which is available in the competition notebook environment.

## Quick start on Kaggle

1. Create a Kaggle notebook with the competition data attached.
2. Add `phase_query_sensor_model.py` and `kaggle_submission.py` as notebook inputs, or update the source path in `notebook-training.ipynb`.
3. Run `notebook-training.ipynb` to train the full-sensor and IMU-only ensembles.
4. Save the training notebook output as a Kaggle notebook version.
5. Update `SOURCE_DIR` in `notebook-submission.ipynb` to point to that saved output.
6. Run the submission notebook with internet access disabled, as required by the competition.

The training notebook produces:

```text
artifacts_phase_query/
|-- phase_query_sensor_full_5fold.pt
|-- phase_query_sensor_imu_5fold.pt
|-- phase_query_sensor_full_5fold.json
|-- phase_query_sensor_imu_5fold.json
`-- phase_query_oof_* diagnostics
```

## Command-line training

Run a small smoke test first:

```bash
python phase_query_sensor_model.py \
  --data-dir /path/to/cmi-data \
  --output-dir artifacts_phase_query \
  --sensor-mode full \
  --quick
```

Train the full-sensor model:

```bash
python phase_query_sensor_model.py \
  --data-dir /path/to/cmi-data \
  --output-dir artifacts_phase_query \
  --sensor-mode full \
  --rebuild-cache \
  --folds 5 \
  --max-len 160 \
  --epochs 100 \
  --patience 25 \
  --batch-size 48 \
  --phase-loss-weight 0.12 \
  --rotation-dropout-prob 0.05
```

Repeat with `--sensor-mode imu` to create the IMU-only bundle:

```bash
python phase_query_sensor_model.py \
  --data-dir /path/to/cmi-data \
  --output-dir artifacts_phase_query \
  --sensor-mode imu \
  --rebuild-cache \
  --folds 5 \
  --max-len 160 \
  --epochs 100 \
  --patience 25 \
  --batch-size 48 \
  --phase-loss-weight 0.12 \
  --rotation-dropout-prob 0.05
```

Cached, preprocessed arrays are reused unless `--rebuild-cache` is supplied. Model bundles include fold weights, feature scalers, architecture metadata, out-of-fold score, and the calibrated decoder.

## Submission inference

In the Kaggle environment, point the inference script to both trained bundles:

```python
import os

os.environ["CMI_FULL_MODEL_PATH"] = "/path/to/phase_query_sensor_full_5fold.pt"
os.environ["CMI_IMU_MODEL_PATH"] = "/path/to/phase_query_sensor_imu_5fold.pt"
```

Then run:

```bash
python kaggle_submission.py
```

The script uses the competition inference gateway and writes `submission.parquet`. A sequence is routed to the IMU model only when every thermal and ToF value is non-finite; otherwise, it uses the full-sensor model.
