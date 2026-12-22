
# CIC-IDS2017 | Leakage-Free Intrusion Detection with PyTorch MLP

**Deep Learning in Cybersecurity — Assignment 1**

**Artur Belgibaev | CS-2404 | Astana IT University**

A binary network intrusion detection project comparing a
PyTorch MLP, HistGradientBoosting, and Logistic Regression.

### Key Results

| Metric | Result |
|---|---|
| Dataset | 2.83 million network flows |
| Best Test PR-AUC | 0.9933 (HistGB) |
| MLP Test PR-AUC | 0.9806 |
| MLP inference | ~5× faster than HistGB |
| Evaluation | Leakage-free splits and unseen-attack tests |

### Notebooks (executed, with all outputs)

| Notebook | What is inside |
|---|---|
| [assignment1_cicids2017.ipynb](notebooks/assignment1_cicids2017.ipynb) | Full pipeline: data audit, leakage-free split, baselines, MLP training, test, regime shift, error analysis |
| [error_groups.ipynb](notebooks/error_groups.ipynb) | What the missed flows have in common |

If GitHub does not render a notebook, open it in
[nbviewer](https://nbviewer.org/github/Arturski22813/cicids2017-intrusion-detection/blob/main/notebooks/assignment1_cicids2017.ipynb).

All numbers in this README and in the report come from these notebooks
(`outputs/results.json`, model checkpoints `outputs/mlp_seed*.pt`).

### Technologies

Python · PyTorch · scikit-learn · pandas · NumPy · Jupyter

---

# Intrusion Detection on CIC-IDS2017 with a PyTorch MLP

**Artur Belgibaev, CS-2404.** Assignment 1, Deep Learning in Cybersecurity, Astana IT University, 2026-2027. Completed 15 December 2026.

The project classifies network flows as benign or attack and asks a harder question than most notebooks on this dataset: what is left of the score when Train and Test share no session, and when the attack is new?

## Results

Held-out Test (Monday to Thursday, later minutes of known attacks). Mean ± standard deviation over seeds 42, 1024, 2026; Logistic Regression is deterministic.

| | Logistic Regression | HistGradientBoosting | MLP |
|---|---|---|---|
| **PR-AUC** | 0.7350 | **0.9933 ± 0.0005** | 0.9806 ± 0.0062 |
| Precision | 0.7505 | 0.9912 ± 0.0006 | 0.9910 ± 0.0113 |
| Recall | 0.6500 | **0.8627 ± 0.0120** | 0.6855 ± 0.0770 |
| Macro F1 | 0.8410 | **0.9593 ± 0.0035** | 0.9001 ± 0.0251 |
| Weighted F1 | 0.9710 | **0.9926 ± 0.0006** | 0.9826 ± 0.0041 |
| FPR | 1.13% | 0.04% | 0.04% |
| Train time, s | 50.8 | 55.4 | 207.0 |
| Inference, ms per 1,000 flows | 0.11 | 9.38 | 1.81 |
| Friday PR-AUC (unseen attacks) | 0.7379 | **0.9448 ± 0.0053** | 0.8935 ± 0.0279 |

![Precision-recall curves](figures/05_pr_curves.png)

Main findings:

- **The split matters.** With a random row split, 48.9% of test flows share a session with Train, and recall looks like 0.97.
- **The threshold breaks before the ranking does.** The MLP ranks flows well, but its validation-tuned threshold is too strict for attacks that change shape.
- **TCP-stack features are a trap.** They raise HistGB recall on Test to 0.96 and drop it to 0.003 on Friday.

## Structure

```
notebooks/assignment1_cicids2017.ipynb   full pipeline with outputs (parts A to D)
notebooks/error_groups.ipynb             what the missed flows have in common
src/data.py                              loading, audit, sessions, split, preprocessing
src/models.py                            MLP, focal loss, training loop
src/evaluate.py                          metrics, threshold choice, latency, slow-down test
figures/  outputs/  report/              plots, tables and checkpoints, report
```

## Run it

1. Python 3.10+ and about 8 GB of RAM. `pip install -r requirements.txt`
2. Download `GeneratedLabelledFlows.zip` from the [CIC-IDS2017 page](https://www.unb.ca/cic/datasets/ids-2017.html) and unpack the eight CSV files into `data/raw/`. The smaller `MachineLearningCSV.zip` does not work: it has no IPs or timestamps.
3. `jupyter notebook notebooks/assignment1_cicids2017.ipynb`, then *Run All*. It took 50 minutes on 2 CPU cores without a GPU. Run `error_groups.ipynb` after it.

The dataset is not included in this repository.

## Data and AI use

Data: I. Sharafaldin, A. H. Lashkari, A. A. Ghorbani, "Toward Generating a New Intrusion Detection Dataset and Intrusion Traffic Characterization", ICISSP 2018. Generative AI (Claude, Anthropic) was used for code, experiments and text; see section 9 of the report.
