"""
LLMOps with MLflow on a real dataset (SQuAD v1.1, reading-comprehension QA).

What it demonstrates
  1. Prompt registry     -> two prompt versions, versioned and loadable by URI
  2. Tracing             -> every LLM call captured automatically (mlflow.openai.autolog)
  3. Evaluation          -> mlflow.genai.evaluate with custom scorers (EM, token-F1, latency)
  4. Run comparison      -> one run per prompt version, compare in the MLflow UI
  5. Promotion           -> alias the winning prompt version as "production"

Setup
  pip install "mlflow>=3.1" openai datasets
  export AZURE_OPENAI_ENDPOINT=...   AZURE_OPENAI_API_KEY=...
  export AZURE_OPENAI_DEPLOYMENT=<your chat deployment name>
  mlflow server --port 5000          # or just use ./mlruns and run `mlflow ui`
"""
import collections
import os
import re
import string
import time

import mlflow
from datasets import load_dataset
from openai import AzureOpenAI

mlflow.set_tracking_uri("http://127.0.0.1:5000")
mlflow.set_experiment("llmops-squad-demo")
mlflow.openai.autolog()  # traces every call

client = AzureOpenAI(
    azure_endpoint=os.environ["AZURE_OPENAI_ENDPOINT"],
    api_key=os.environ["AZURE_OPENAI_API_KEY"],
    api_version="2024-06-01",
)
DEPLOYMENT = os.environ["AZURE_OPENAI_DEPLOYMENT"]
N_SAMPLES = 50

# ---------------------------------------------------------------- 1. Data
ds = load_dataset("rajpurkar/squad", split="validation").shuffle(seed=42).select(range(N_SAMPLES))
eval_data = [
    {
        "inputs": {"context": r["context"], "question": r["question"]},
        "expectations": {"answers": r["answers"]["text"]},  # list of gold answers
    }
    for r in ds
]

# ---------------------------------------------------------------- 2. Prompt registry
PROMPT_NAME = "squad-qa"
v1 = mlflow.genai.register_prompt(
    name=PROMPT_NAME,
    template=(
        "Answer the question using the context.\n\n"
        "Context: {{context}}\n\nQuestion: {{question}}\nAnswer:"
    ),
    commit_message="v1: naive prompt",
)
v2 = mlflow.genai.register_prompt(
    name=PROMPT_NAME,
    template=(
        "You are an extractive QA system. Answer ONLY with the shortest exact span "
        "from the context that answers the question. No explanation, no full sentences.\n\n"
        "Context: {{context}}\n\nQuestion: {{question}}\nAnswer:"
    ),
    commit_message="v2: force short extractive answers",
)


# ---------------------------------------------------------------- 3. Scorers
def _norm(s: str) -> str:
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def _f1(pred: str, gold: str) -> float:
    p, g = _norm(pred).split(), _norm(gold).split()
    common = collections.Counter(p) & collections.Counter(g)
    overlap = sum(common.values())
    if not p or not g or overlap == 0:
        return 0.0
    prec, rec = overlap / len(p), overlap / len(g)
    return 2 * prec * rec / (prec + rec)


from mlflow.genai.scorers import scorer


@scorer
def exact_match(outputs, expectations) -> float:
    return float(any(_norm(outputs["answer"]) == _norm(g) for g in expectations["answers"]))


@scorer
def token_f1(outputs, expectations) -> float:
    return max(_f1(outputs["answer"], g) for g in expectations["answers"])


@scorer
def latency_s(outputs) -> float:
    return outputs["latency_s"]


@scorer
def answer_words(outputs) -> int:
    return len(outputs["answer"].split())


# ---------------------------------------------------------------- 4. Evaluate each prompt version
def make_predict_fn(prompt_uri: str):
    prompt = mlflow.genai.load_prompt(prompt_uri)

    def predict(context: str, question: str) -> dict:
        t0 = time.time()
        resp = client.chat.completions.create(
            model=DEPLOYMENT,
            temperature=0,
            messages=[{"role": "user", "content": prompt.format(context=context, question=question)}],
        )
        return {"answer": resp.choices[0].message.content.strip(), "latency_s": time.time() - t0}

    return predict


results = {}
for v in (v1, v2):
    uri = f"prompts:/{PROMPT_NAME}/{v.version}"
    with mlflow.start_run(run_name=f"{PROMPT_NAME}-v{v.version}"):
        mlflow.log_params({"prompt_uri": uri, "model": DEPLOYMENT, "temperature": 0, "n_samples": N_SAMPLES})
        res = mlflow.genai.evaluate(
            data=eval_data,
            predict_fn=make_predict_fn(uri),
            scorers=[exact_match, token_f1, latency_s, answer_words],
        )
        results[v.version] = res.metrics
        print(f"v{v.version}:", res.metrics)

# ---------------------------------------------------------------- 5. Promote the winner
# Metric keys look like "token_f1/mean"; adjust if your MLflow version names them differently.
best = max(results, key=lambda k: results[k]["token_f1/mean"])
mlflow.genai.set_prompt_alias(PROMPT_NAME, alias="production", version=best)
print(f"Promoted {PROMPT_NAME} v{best} -> alias 'production'")
print("App code can now load: prompts:/squad-qa@production")
