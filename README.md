# LLMOps_MLFlow

# LLMOps with MLflow: Prompt Versioning, Tracing and Evaluation on SQuAD

A small, end-to-end LLMOps example. It compares two versions of a prompt on a real dataset
(SQuAD v1.1), tracks everything in MLflow, and promotes the better prompt to a `production`
alias, all from one script.

## What this project demonstrates

| Stage | How it is done here |
|---|---|
| **Prompt registry** | Two prompt versions are registered with MLflow and loaded by URI |
| **Tracing** | `mlflow.openai.autolog()` captures every LLM call (prompt, response, tokens, timing) |
| **Evaluation** | `mlflow.genai.evaluate` with custom scorers: exact match, token F1, latency, answer length |
| **Experiment tracking** | One MLflow run per prompt version, with parameters and metrics logged |
| **Promotion** | The best version by mean F1 gets the `production` alias |

## Project structure

```
.
├── llmops_mlflow_squad.py   # the full pipeline
├── requirements.txt
├── .gitignore
└── README.md
```

## Prerequisites

- Python 3.10 or later
- An Azure OpenAI resource with a chat model deployment (endpoint, API key, deployment name)
- Internet access to download the SQuAD dataset from Hugging Face on first run

## Setup

### 1. Clone the repo and create a virtual environment

**Windows (PowerShell)**

```powershell
git clone https://github.com/YOUR_GITHUB_LINK.git
cd <repo-folder>
python -m venv .venv
.venv\Scripts\activate
```

**macOS / Linux**

```bash
git clone https://github.com/YOUR_GITHUB_LINK.git
cd <repo-folder>
python -m venv .venv
source .venv/bin/activate
```

### 2. Install dependencies

```
pip install -r requirements.txt
```

`requirements.txt`:

```
mlflow>=3.1
openai
datasets
```

### 3. Set your Azure OpenAI credentials

The script reads three environment variables. **Never commit real keys to Git.**

**Windows (PowerShell)**

```powershell
$env:AZURE_OPENAI_ENDPOINT = "https://<your-resource>.openai.azure.com/"
$env:AZURE_OPENAI_API_KEY = "<your-key>"
$env:AZURE_OPENAI_DEPLOYMENT = "<your-deployment-name>"
```

**macOS / Linux**

```bash
export AZURE_OPENAI_ENDPOINT="https://<your-resource>.openai.azure.com/"
export AZURE_OPENAI_API_KEY="<your-key>"
export AZURE_OPENAI_DEPLOYMENT="<your-deployment-name>"
```

Running in a notebook? Set them in a cell with `os.environ[...]` before running the pipeline.
If you prefer a `.env` file, add it to `.gitignore` and load it with `python-dotenv`.

### 4. Start the MLflow tracking server

The script logs to `http://127.0.0.1:5000`, so a server must be running. Open a **separate
terminal**, activate the same virtual environment, and run:

```
mlflow server --host 127.0.0.1 --port 5000
```

Leave it running, then check that http://127.0.0.1:5000 opens the MLflow UI.

**No server option:** to use a local database instead, change this line in
`llmops_mlflow_squad.py`:

```python
mlflow.set_tracking_uri("sqlite:///mlflow.db")
```

and view results with `mlflow ui --backend-store-uri sqlite:///mlflow.db`.

## Run

```
python llmops_mlflow_squad.py
```

The script will:

1. Load 50 random SQuAD validation questions (fixed seed, so runs are reproducible).
2. Register two prompt versions in the MLflow prompt registry.
3. Evaluate each version, one MLflow run per version.
4. Print aggregate metrics for each version.
5. Set the alias `production` on the version with the best mean token F1.

## Viewing the results

Open http://127.0.0.1:5000 and look at:

- **Experiments > `llmops-squad-demo`:** one run per prompt version. Select both and click
  *Compare* to see the metrics side by side.
- **Traces:** each LLM call with its exact prompt, response, token usage and latency.
  Open any low-scoring row to see what the model saw and said.
- **Prompts > `squad-qa`:** the registered versions and the `production` alias.

## The two prompts being compared

| Version | Idea |
|---|---|
| v1 | Naive: "Answer the question using the context." |
| v2 | Forces the shortest exact span from the context, with no explanation |

SQuAD gold answers are short spans, so a verbose model scores low on exact match even when it
is correct. The two versions test whether a stricter prompt closes that gap.

## Metrics

| Scorer | What it measures |
|---|---|
| `exact_match` | 1.0 if the normalized prediction equals any gold answer |
| `token_f1` | Word overlap with the best-matching gold answer (partial credit) |
| `latency_s` | Seconds per call |
| `answer_words` | Length of the answer, a signal of verbosity |

Normalization follows the standard SQuAD rules: lowercase, remove punctuation and articles,
collapse whitespace.

## Using the promoted prompt in your app

```python
import mlflow

prompt = mlflow.genai.load_prompt("prompts:/squad-qa@production")
text = prompt.format(context="...", question="...")
```

Moving the `production` alias to another version changes what your app uses without a code
change, and moving it back is an instant rollback.

## Customizing

- **More data:** change `N_SAMPLES` in the script.
- **New prompt version:** call `mlflow.genai.register_prompt(...)` with a new template and add
  it to the evaluation loop.
- **New metric:** write a function decorated with `@scorer` and add it to the `scorers` list.
- **Different model:** change the `AZURE_OPENAI_DEPLOYMENT` variable.

## Troubleshooting

| Problem | Fix |
|---|---|
| `ConnectionRefusedError` / `API request to http://127.0.0.1:5000 failed` | The MLflow server isn't running. Start it (step 4) or switch to the SQLite URI. |
| `KeyError: 'AZURE_OPENAI_ENDPOINT'` | The environment variables aren't set in the shell or notebook running the script. |
| `mlflow` is not recognized | The virtual environment isn't active. Activate it, or use `python -m mlflow server`. |
| Port 5000 already in use | Use another port, e.g. `--port 5001`, and update the tracking URI to match. |
| `KeyError: 'token_f1/mean'` at promotion | Metric key names can differ between MLflow versions. Print `res.metrics` and use the key shown. |
| `mlflow.genai` not found | Upgrade MLflow: `pip install -U "mlflow>=3.1"`. |

## Results

> Add your own results here after running the pipeline, for example a screenshot of the MLflow
> run comparison and a table of v1 vs v2.

| Prompt version | Exact match | Token F1 | Avg latency (s) | Avg answer words |
|---|---|---|---|---|
| v1 | | | | |
| v2 | | | | |

## Notes

- The evaluation uses 50 examples, so treat the numbers as a demonstration, not a benchmark.
- Scorers are deterministic. For open-ended tasks, add an LLM-as-judge scorer such as
  correctness or faithfulness.

## License

Add a license of your choice (for example MIT).
