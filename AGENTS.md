# Persistent Instructions for Future Work

## Development discipline

Work one approved phase at a time. Do not implement later stages without explicit user instruction. Do not silently change the PSPNet/ResNet101 architecture or the dataset strategy. Before an important implementation decision, explain its reason. Keep paths configurable, preserve reproducibility, and save progress to persistent storage.

Never modify or delete the original FloodNet dataset. Do not use unlabeled images for supervised training at this stage. Only consume image-mask pairs approved in the final manifest. Keep overlapping scenes in the same split, calculate class weights only from training data, and never tune with the held-out test split. Do not claim fabricated metrics or direct reproduction of the paper.

## Teaching and code standards

Use meaningful names, beginner-friendly comments, docstrings, and straightforward code. Avoid unnecessary abstractions and unexplained compact code.

For every implemented Python module, create a separate Markdown explanation in `docs/`. Explain the module purpose; every import; classes and functions; function parameters; important operations; inputs and outputs; tensor shapes and dtypes; relevant mathematical logic; choices and alternatives; numerical examples where useful; module connections; likely errors and fixes; a small verification test; expected example outputs clearly separated from measured results; and possible viva questions with answers.

## Technical invariants

Use 512 x 512 initially. Resize RGB images bilinearly and masks with nearest-neighbor interpolation. Normalize images with ImageNet statistics; preserve mask IDs as long integers. Apply synchronized geometric augmentation only to training and deterministic preprocessing to validation/test. Keep raw logits for cross-entropy. Expected output has ten class channels and predictions use class-dimension argmax.

Training must support Google Colab GPU, checkpoints, resume, polynomial decay, small-batch batch-normalization handling, and mixed precision when supported. Select models using validation mIoU.

## GitHub and Google Colab workflow

The Git repository root is this project folder. Commit only source code, configuration, tests, scripts, notebooks intentionally created as source, and documentation. Never commit or force-add original dataset files, approved dataset manifests, split manifests, checkpoints, results, model weights, `.env` files, credentials, keys, or access tokens. Respect `.gitignore`; inspect `git status` before staging and use explicit `git add src configs docs scripts tests README.md AGENTS.md PROJECT.md requirements.txt .gitignore` rather than broad force-add commands.

In Google Colab, clone repository code to the configurable `project_root` (currently `/content/FloodNet_Project_2`). Keep all durable data and generated artifacts in `/content/drive/MyDrive/FloodNet-Project`, using the absolute/configurable paths in `configs/config.yaml`. Do not change persistent data paths to point inside the cloned repository. Pull code updates deliberately with `git pull --ff-only origin main`; never store a GitHub token in a tracked file or command URL. Do not create repositories, publish branches, add remotes, or push unless the user explicitly authorizes that external action.
