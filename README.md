# ChurnGuard

End-to-end customer churn prediction for a telecom company: from a raw CSV to a
containerised prediction API, with data checks, data versioning, experiment
tracking and CI.

- Project charter: [docs/charter.md](docs/charter.md)
- Definition of done: [docs/definition_of_done.md](docs/definition_of_done.md)

## How it fits together

```
Pipeline (DVC + MLflow)
  raw CSV → ingest → validate → featurize → train → evaluate → registry (@champion)

Delivery (GitHub Actions + Docker)
  branch → pull request → CI → Docker image → FastAPI service (/health, /predict)
```

## Repository layout

```
churnguard/
├── .github/workflows/   CI pipeline
├── configs/             Environment settings: dev.yaml, staging.yaml, prod.yaml
├── data/                raw/ interim/ processed/ (tracked by DVC, not Git)
├── docs/                Charter, definition of done, model card
├── models/              Saved model files (tracked by DVC)
├── reports/             Data quality report, metrics, charts
├── src/churnguard/
│   ├── config.py        Typed settings and parameters
│   ├── data/            Column names, ingest, schema contract, drift check
│   ├── features/        Shared feature building (training and API)
│   ├── models/          Train, evaluate, predict, register
│   └── api/             FastAPI application
├── tests/               unit/ and integration/ pytest tests
├── params.yaml          Experiment parameters (seed, split sizes, model settings)
└── pyproject.toml       Dependencies and tool settings; exact versions in uv.lock
```

## Getting started

Requirements: Python 3.11 or 3.12, [uv](https://docs.astral.sh/uv/) and Git.

```powershell
# 1. Create .venv and install the exact versions from uv.lock
uv sync

# 2. Activate the virtual environment
.venv\Scripts\Activate.ps1        # Windows PowerShell
# source .venv/bin/activate       # macOS / Linux

# 3. Install the Git hooks (once per clone)
pre-commit install

# 4. Create your local settings file and fill in any secrets
copy .env.example .env
```

## Dataset

| | |
|---|---|
| Name | Telco Customer Churn |
| Source | <https://www.kaggle.com/datasets/blastchar/telco-customer-churn> |
| File | `data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv` |
| Size | 7,043 customers, 21 columns |
| Target | `Churn` (Yes / No), about 26.5% Yes |
| Downloaded | 2026-11-14 |

The file is not stored in Git. Download it from the source above and place it
at the path shown.

### Data handling decisions

- **Blank `TotalCharges`:** 11 rows have a blank instead of a number. All of
  them have `tenure = 0`: brand-new customers who have not paid a bill yet, so
  the blank is filled with `0`. A blank on any customer with `tenure > 0` is
  left missing on purpose, so the data quality checks can catch it.
- **Train / scoring split:** 80% of rows are used for training and 20% are
  kept as a "scoring" file that stands in for new customers. The split is
  stratified on `Churn` and seeded, so it is identical on every run.
- **Train / test split:** the training file is split again (80/20) before any
  preprocessing is fitted, so the test score is an honest estimate.

## Experiment tracking (MLflow)

The `train` and `register` stages log to an MLflow tracking server, so start
it first in a separate terminal and leave it running:

```powershell
mlflow server --backend-store-uri sqlite:///mlflow.db `
  --artifacts-destination ./mlartifacts `
  --host 0.0.0.0 --port 5000 `
  --allowed-hosts "localhost:*,127.0.0.1:*,host.docker.internal:*"
```

- Runs, metrics and the model registry go into `mlflow.db`; model files and
  charts go into `mlartifacts/`. Both are git-ignored.
- Model files are *served by the server over HTTP* instead of being read from
  a folder on your disk. That is what lets the Docker container download the
  champion model: it cannot see your laptop's file system.
- `--allowed-hosts` lists the host names the server answers to; the container
  reaches your laptop as `host.docker.internal`.
- Open <http://localhost:5000> to compare runs and see the `champion` alias.

## Running the pipeline

```powershell
dvc pull     # download the data and model versions recorded in dvc.lock
dvc repro    # run every stage whose inputs changed (MLflow server must be running)
```

The six stages are defined in [`dvc.yaml`](dvc.yaml):

| Stage | Reads | Writes |
|---|---|---|
| `ingest` | raw CSV | `data/interim/train.csv`, `scoring.csv` |
| `validate` | interim files | `reports/data_quality.json` (stops the pipeline on failure) |
| `featurize` | interim train file | `data/processed/train.csv`, `test.csv` |
| `train` | processed train file | `models/model.joblib`, `reports/train_summary.json`, MLflow runs |
| `evaluate` | model, processed test file | `reports/metrics.json`, `reports/figures/` |
| `register` | metrics, train summary | `reports/registration.json`, registry aliases |

Each stage can also be run on its own, for example
`python -m churnguard.data.validate`.

Useful commands:

| Command | Shows |
|---|---|
| `dvc dag` | The stages and how they depend on each other |
| `dvc status` | Which stages are out of date |
| `dvc metrics show` | Test scores of the current model |
| `dvc metrics diff` | How test scores changed since the last commit |
| `dvc params diff` | Which parameters changed since the last commit |

## Data versioning: why Git for code and DVC for data

Git is built for small text files: it stores every version of every file, so
committing a dataset or model would make the repository huge and slow, and
GitHub rejects files over 100 MB. DVC keeps the large files in separate
storage (the *remote*) and puts only a small pointer file in Git, holding the
file's hash (its fingerprint). Because the pointer is versioned in Git, every
commit records exactly which data and model belong to that code. `dvc pull`
fetches those files, and `dvc repro` rebuilds anything that is out of date,
so anyone can reproduce the same model from the same commit.

### Storage layout

| Path | Contents | Versioned by |
|---|---|---|
| `data/raw/` | Original download, never edited | DVC (`*.csv.dvc` pointer in Git) |
| `data/interim/` | Cleaned train and scoring files | DVC (pipeline output) |
| `data/processed/` | Model-ready train and test features | DVC (pipeline output) |
| `models/` | Trained model file | DVC (pipeline output) |
| `reports/` | Quality report, metrics, train summary, registration | Git (small JSON); charts in DVC |
| `dvc.yaml`, `dvc.lock`, `params.yaml` | Pipeline definition, exact hashes, parameters | Git |

### Remote

The default remote `localstore` is a folder outside the project
(`../dvc-storage`, next to the assessment folder), configured in
`.dvc/config`. To use cloud storage instead, add it with
`dvc remote add -d <name> s3://<bucket>/<path>` and keep the credentials in
`.env` or `dvc remote modify --local`, which writes to the git-ignored
`.dvc/config.local`. Never commit storage passwords.

### How CI gets the data

CI cannot reach the local remote. The same dataset is published publicly,
so the `data-check` and `pipeline` jobs download it
([`.github/actions/get-raw-data`](.github/actions/get-raw-data/action.yml)),
convert it to the original file's Windows line endings, and compare its MD5
with the hash in `data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv.dvc`. The job
continues only if they match, which proves CI uses exactly the data version
committed in Git.

## Prediction API in Docker

The API (`src/churnguard/api/main.py`) has two endpoints:

- `GET /health`: `{"status": "ok", "model_version": "1"}`, or `503` if no model is loaded
- `POST /predict`: customer details in, churn probability out

At startup it loads `models:/churnguard@champion` from MLflow, so the image
never contains a model, data or secrets. The MLflow address is passed in when
the container starts.

```powershell
docker build -t churnguard-api .
docker run -d -p 8000:8000 `
  -e CHURNGUARD_MLFLOW__TRACKING_URI=http://host.docker.internal:5000 `
  churnguard-api
```

Example request (only `tenure`, `MonthlyCharges` and `Contract` are required):

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"tenure": 2, "Contract": "Month-to-month", "MonthlyCharges": 85.5, "TotalCharges": 171.0, "InternetService": "Fiber optic", "PaymentMethod": "Electronic check"}'
# {"churn_probability":0.8728,"will_churn":true,"model_version":"1"}
```

Interactive API docs: <http://localhost:8000/docs>.

### How the image is built

| Practice | Where | Why |
|---|---|---|
| Multi-stage build | `Dockerfile` (`builder` → `runtime`) | Build tools, dev libraries and caches stay in the builder stage |
| Dependencies before code | `COPY pyproject.toml uv.lock` then `uv sync`, code copied last | A code-only change reuses the cached install layer |
| Runtime libraries only | `uv sync --frozen --no-default-groups` | No test, lint, DVC or plotting tools in the image |
| Allow-list `.dockerignore` | `.dockerignore` | `.git`, `.env`, `.venv`, `data/`, models and notebooks can never be copied in |
| Non-root user | `USER 10001` | A bug in the app cannot get root rights in the container |
| Health check | `HEALTHCHECK` calling `/health` | Docker reports the container `unhealthy` if the model is not loaded |
| No secrets in the image | Settings passed with `-e` at start | The same image runs in every environment |

Image size, measured with `docker image ls`:

| Build | Size |
|---|---|
| Single stage (whole project, `uv sync` with all dependency groups) | 1.4 GB |
| Multi-stage (this `Dockerfile`) | 837 MB |

## Configuration

| What | Where | Example |
|---|---|---|
| Environment settings (paths, log level, MLflow address) | `configs/dev.yaml`, `staging.yaml`, `prod.yaml` | `log_level: DEBUG` |
| Experiment parameters (seed, split sizes, model settings) | `params.yaml` | `random_seed: 42` |
| Secrets | `.env` (never committed); template in `.env.example` | `MLFLOW_TRACKING_PASSWORD=` |

- Choose the environment with `APP_ENV` (`dev`, `staging` or `prod`; default `dev`).
- Override any setting with an environment variable prefixed `CHURNGUARD_`;
  nested keys use a double underscore, for example
  `CHURNGUARD_MLFLOW__TRACKING_URI=http://localhost:5000`.
- Both files are validated on load, so a typo or wrong type fails immediately.

## Continuous integration

Every pull request into `main` runs [`.github/workflows/ci.yml`](.github/workflows/ci.yml):

| Job | What it does | Artifact |
|---|---|---|
| `lint` | ruff lint and format check | |
| `typecheck` | mypy in strict mode | |
| `test` | pytest, fails below 80% coverage | `coverage-report` |
| `data-check` | Get the raw data (verified against its DVC hash), ingest, run the data quality checks; fails if any check fails | `data-quality-report` |
| `pipeline` | Get the raw data, rebuild every stage with `dvc repro --force` on a clean machine, fail if the scores differ from the committed `reports/metrics.json` | `pipeline-reports` |
| `docker` | Build, smoke test, security scan, SBOM, publish (runs only if the three jobs above pass) | `trivy-report`, `sbom.spdx.json` |

### The docker job

1. **Build** the image once and keep it on the runner, so every later step
   checks exactly the image that gets published.
2. **Smoke test.** CI cannot reach the team's MLflow server or the real data,
   so it starts a temporary MLflow server and registers a small model trained
   on synthetic customers as `champion`
   ([`tests/smoke/seed_registry.py`](tests/smoke/seed_registry.py)). It then
   starts the container, waits for Docker's `HEALTHCHECK` to report `healthy`,
   and calls `/health` and `/predict`
   ([`tests/smoke/test_container.py`](tests/smoke/test_container.py)).
3. **Scan with Trivy.** A full report of every finding is saved as an
   artifact. The job fails if any **CRITICAL** vulnerability has a fixed
   version available; unfixed ones are reported, since there is nothing to
   upgrade to yet.
4. **SBOM with Syft**, saved as an artifact (see below).
5. **Publish** to GitHub Container Registry. This happens only for pushes to
   `main` and version tags, never for pull requests.

Run the smoke tests yourself against a running container:

```powershell
$env:CHURNGUARD_SMOKE_URL = "http://localhost:8000"
pytest tests/smoke --no-cov
```

Without `CHURNGUARD_SMOKE_URL` they are skipped, so a normal `pytest` run
does not need Docker.

### Image tags

Images are published as `ghcr.io/<owner>/churnguard-api` with:

| Tag | When | Example |
|---|---|---|
| `sha-<commit>` | Every publish | `sha-5a9899f` |
| `v<version>` | A Git version tag is pushed | `v1.0.0` |
| `latest` | A push to `main` | `latest` |

The commit tag ties each image to the exact code that built it; `latest`
moves, so deployments should use a commit or version tag. To release a
version:

```powershell
git tag v1.0.0
git push origin v1.0.0
```

### Security scan results

Trivy 0.70.0 on `python:3.12-slim` (Debian 13), measured locally:

| Severity | Found | With a fix available |
|---|---|---|
| CRITICAL | 0 | 0 |
| HIGH | 54 | 1 |
| MEDIUM | 84 | 5 |

All findings are in Debian system packages of the base image; the Python
libraries had none. The gate passes. New base image releases pick up the
Debian fixes, so rebuilding regularly keeps this list short.

### Why an SBOM

An SBOM (Software Bill of Materials) is a complete list of every package
inside the image, with exact versions, like an ingredients label. When a new
vulnerability is announced in some library, a company with SBOMs can search
them and know within minutes which of its images and services are affected,
instead of inspecting each one by hand. Customers and regulators
increasingly require one as proof of what is being shipped. It also helps
check licences, because it lists every third-party component. Ours is
generated by Syft in the standard SPDX format on every CI run.

## Code quality

| Check | Command | What it catches |
|---|---|---|
| Lint | `ruff check src tests` | Style problems, missing docstrings or type hints, unsafe code |
| Format | `ruff format src tests` | Inconsistent formatting (fixes it) |
| Types | `mypy` | Wrong types passed between functions |
| Tests | `pytest` | Broken behaviour; fails below 80% coverage |
| All Git hooks | `pre-commit run --all-files` | Everything above that runs on commit, plus secret scanning |

The pre-commit hooks run ruff, basic file checks, a large-file guard and the
gitleaks secret scanner on every commit.
