# FloodNet PSPNet Project

Semantic-segmentation project for FloodNet Challenge Track 1. GitHub stores version-controlled code; Google Drive stores the dataset, manifests, model weights, checkpoints, and generated results. Read `PROJECT.md` for requirements and `AGENTS.md` for persistent development rules.

## Repository contents

- `src/`: Python source code.
- `configs/`: configurable experiment and storage paths.
- `docs/`: beginner-friendly module explanations.
- `scripts/` and `tests/`: verification and automated tests.
- `notebooks/`: source notebooks when intentionally added.

The original dataset is never changed or committed.

## Storage layout

| Location | Contents | Git status |
| --- | --- | --- |
| Local project / GitHub repository | Code, configs, tests, scripts, notebooks, and documentation | Commit these files. |
| `/content/FloodNet_Project_2` in Colab | Disposable clone of the code repository | Recreated by `git clone`. |
| `/content/drive/MyDrive/FloodNet-Project` | Dataset, `final_dataset.json`, `splits/`, checkpoints, and results | Never commit or upload to GitHub. |

`configs/config.yaml` keeps the code location and the absolute Google Drive storage paths separate. It can be adjusted for another persistent-storage location without changing source code.

## One-time GitHub setup

1. On GitHub, select **New repository**, choose a name such as `FloodNet-Project`, and choose visibility yourself. Leave the repository empty: do not ask GitHub to add a README, `.gitignore`, or license.
2. Creating a repository in the browser is your explicit publishing decision. This project does not create a GitHub repository or upload files for you.
3. In PowerShell, open the project folder and replace `YOUR-ACCOUNT` and `YOUR-REPOSITORY` with the empty repository’s URL.

```powershell
cd "C:\Users\vardh\OneDrive\Documents\FloodNet_model_psp\FloodNet-Project"
git status
git add src configs docs scripts tests notebooks README.md AGENTS.md PROJECT.md requirements.txt .gitignore
git diff --cached
git commit -m "Initialize FloodNet project workflow"
git remote add origin https://github.com/YOUR-ACCOUNT/YOUR-REPOSITORY.git
git push -u origin main
```

Command meanings:

- `git status` lists changed, untracked, and staged files before action.
- `git add ...` stages only the named code and documentation paths. Ignored data should not be staged.
- `git diff --cached` previews exactly what the next commit contains.
- `git commit -m ...` makes a local history snapshot; it does not upload anything.
- `git remote add origin ...` stores the GitHub destination locally. Never place a token in this URL.
- `git push -u origin main` uploads `main` after you created the repository and authenticated with GitHub.

For each later code change:

```powershell
git status
git add src configs docs scripts tests notebooks README.md AGENTS.md PROJECT.md requirements.txt .gitignore
git diff --cached
git commit -m "Describe the change"
git push
```

Use a personal access token only when GitHub prompts you, or configure SSH/Git Credential Manager. Never save a token in a tracked source file, notebook, command URL, or `.env` file.

## Google Colab workflow

Mount Drive for persistent data, then clone code into `/content` rather than Drive:

```python
from google.colab import drive
drive.mount("/content/drive")
```

```bash
!git clone https://github.com/YOUR-ACCOUNT/YOUR-REPOSITORY.git /content/FloodNet_Project_2
%cd /content/FloodNet_Project_2
!pip install -r requirements.txt
!python -m unittest tests.test_manifest_formats -v
```

For a later Colab session, reuse the clone and download only approved code updates:

```bash
%cd /content/FloodNet_Project_2
!git pull --ff-only origin main
!pip install -r requirements.txt
```

`git clone` creates a disposable code copy. `git pull --ff-only origin main` downloads linear updates and stops instead of creating an unexpected merge. Neither command changes Drive data.

Run Phase 2 against the Google Drive dataset with Linux shell syntax:

```bash
%cd /content/FloodNet_Project_2
!python src/split_dataset.py \
  --manifest "/content/drive/MyDrive/FloodNet-Project/final_dataset.json" \
  --output-dir "/content/drive/MyDrive/FloodNet-Project/splits" \
  --dataset-root "/content/drive/MyDrive/FloodNet-Project/archive (1)/FloodNet Challenge - Track 1"
!python scripts/verify_phase2.py
```

Complete saved split files are loaded rather than replaced. Use `--overwrite` only after reviewing a deliberate split change. Do not run `git add -f` on ignored data, credentials, or model artifacts.

## Phase 3 model verification

PSPNet source is in `src/model.py`. It uses a trainable torchvision ResNet101 encoder with output stride 8, GroupNorm in newly initialized PPM/head layers, and no softmax before logits are returned. Verification uses synthetic tensors only; it neither reads the FloodNet dataset nor trains a model.

```bash
%cd /content/FloodNet_Project_2
!python -m unittest tests.test_model -v
!python scripts/verify_phase3.py
```

The default uses `pretrained=False`, so tests do not require an internet download. To separately verify ImageNet ResNet101 weight loading on a Colab runtime with network access, run:

```bash
!python scripts/verify_phase3.py --pretrained
```

Expected 512×512 batch-one dimensions are layer3 `[1, 1024, 64, 64]`, layer4 `[1, 2048, 64, 64]`, PPM output `[1, 4096, 64, 64]`, and main logits `[1, 10, 512, 512]`. Synthetic logits and masks are architecture checks, not FloodNet predictions or metrics.

## Phase 4 loss and metrics verification

Phase 4 reads only `/content/drive/MyDrive/FloodNet-Project/splits/training_class_statistics.json` for class weighting. It never reads validation/test statistics or alters saved splits. Unit tests use temporary JSON and synthetic tensors only.

```bash
%cd /content/FloodNet_Project_2
!python -m unittest tests.test_losses tests.test_metrics -v
!python scripts/verify_phase4.py
```

The verifier prints real saved **training-only** frequencies and derived weights, plus clearly labeled synthetic loss/metric values. It also performs a lightweight `pretrained=False` PSPNet interface check; it does not train the model.

## Phase 5 training and verification

Training is opt-in and stores every real artifact under an explicit Google Drive run directory. It reads only persistent `train.json`, `val.json`, and `training_class_statistics.json`; `test.json` is not loaded. Start the 30-epoch baseline only when ready:

```bash
%cd /content/FloodNet_Project_2
!python -m src.train --config configs/config.yaml --run-dir "/content/drive/MyDrive/FloodNet-Project/results/pspnet_r101_baseline"
```

Resume a stopped baseline without changing its scheduler budget:

```bash
!python -m src.train --config configs/config.yaml --run-dir "/content/drive/MyDrive/FloodNet-Project/results/pspnet_r101_baseline" --resume "/content/drive/MyDrive/FloodNet-Project/checkpoints/pspnet_r101_baseline/last_checkpoint.pth"
```

Verification modes are explicit and never run automatically:

```bash
!python scripts/verify_phase5.py --mode synthetic
!python scripts/verify_phase5.py --mode smoke --batch-size 2
!python scripts/verify_phase5.py --mode smoke --batch-size 4
!python scripts/verify_phase5.py --mode overfit --steps 50
!python scripts/verify_phase5.py --mode pilot
```

Run synthetic verification first. Smoke, overfit, and pilot use actual training data on Colab CUDA but write no baseline checkpoint unless the pilot’s separate directory is selected. Optional faster local file caching is enabled only by passing `--cache-root /content/floodnet_cache`; it copies verified pairs without modifying Drive originals or split manifests.

## Baseline reverification after loss-reporting fix

The archived baseline checkpoint and metrics are preserved. Its historical loss curves are affected by the former accumulator-aliasing bug. The following command reads only `val.json`, the training-only class statistics, the archived run configuration, and `best_model.pth`; it writes new output only to `results/baseline_reverification` and refuses to overwrite an existing nonempty directory.

```bash
%cd /content/FloodNet_Project_2
!python -m unittest tests.test_training -v
!python scripts/verify_baseline.py --expected-best-epoch 27
```

For future runs, `training.selection_metric` is explicitly consumed. Its intended and default value is `validation_foreground_miou`, which compares classes 1–9 only. Do not use the archived baseline `run_config.yaml` as evidence that its saved `validation_mean_iou` label controlled selection: the archived code selected foreground mIoU directly.
