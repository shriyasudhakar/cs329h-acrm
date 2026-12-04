# ACRM: An Axis-Conditioned Reward Model for Multi-Objective Preference Learning

Authors: Shriya Sudhakar (shrisud), Yichen Zhou (yichen27)

ACRM is our new, proposed reward model. It is a single reward model that scores a response conditioned on its natural language axis, for example helpfulness or safety. The way in which it works is the criteria for that axis is placed as part of the prompt, and the reward model will score the response, though per axis. ACRM is trained on both axes, and with the PKU-SafeRLHF dataset, which has separate labels, per prompt and model response pair, for helpfulness and safety. We compare ACRM to two baselines: separate helpfulness and safety reward/cost models (as described in the Safe RLHF paper), as well as a single reward model trained on overall preference labels. The backbone for all models is Llama-3.2-3B with trained LoRA adapters and a linear score head; the loss is a Bradley Terry loss.

## Setup Instructions
### Pre-requisites
If you intend on running training or inference, make sure you have access to Llama-3.2-3B as that is our backbone model that we use throughout (and set up LoRA adapters on top of). You can request access at `meta-llama/Llama-3.2-3B` on hf (https://huggingface.co/meta-llama/Llama-3.2-3B).

If you intend on doing training or inference, you will need access to a GPU. We use https://vast.ai as our compute provider, and rented NVIDIA H100 SXM (80GB).

You are not required to use vast.ai, however. The following instructions should work starting from "Environment" if you work on another GPU or GPU provider. Any Linux machine with an NVIDIA GPU (CUDA 12.4+ driver) and Python 3.11 should work.

#### Renting on vast.ai
Follow these instructions before environment set up if you want to rent a machine on vast, and also set up the appropriate CUDA disk image.

1. Before renting, add your SSH public key at https://cloud.vast.ai/manage-keys/ (keys only apply to instances created afterwards).
2. Select machine to rent on vast.ai. We chose NVIDIA H100. Ensure you select a host that is verified and with high reliability (should be around 99%).
3. When it asks, select the `pytorch/pytorch:2.5.1-cuda12.4-cudnn9-devel`. Set disk to 80GB.
4. Once the instance is running, click its SSH icon to see the ssh command, and run it.
5. Make sure to destroy the vast instance once done or else it will keep charging to your account

Note: make sure that you have loaded in credits (money) before you start as you won't be able to rent a machine otherwise.

#### Anthropic API Key
Part of our project includes running a Claude judge, which would require a Claude API key. Currently, our script is set up only with Anthropic as LLM provider. If you do not provide an Anthropic API Key, then the script will fail loudly, instructing you to provide one. If you choose to use another LLM provider (e.g. OpenRouter), then you should replace the LLM clients in the code with your client of choice.

### Environment & Code Setup
Set up your environment. We use `venv`.

1. `git clone https://github.com/shriyasudhakar/cs329h-acrm.git` and `cd cs329h-acrm`
2. (a) `python3.13 -m venv .venv` if running local/CPU setup (requirements.txt) or (b) `python3.11 -m venv .venv` if running GPU setup (requirements-gpu.txt)
3. `source .venv/bin/activate`
4. (a) `pip install -r requirements.txt` if you are doing development on CPU (b) `pip install -r requirements-gpu.txt` if on GPU
5. `hf auth login`. Follow the CLI instructions to paste in your hugging face access key.
6. Set up your api keys. For Anthropic, run the following in your terminal: `export ANTHROPIC_API_KEY=...` (fill in ... with your key).

CPU: smoke test, evaluation, best-of-N selection (acrm.best_of_n), judge, figures

GPU: training, scoring, generation (acrm.generate, which samples from a 7B model)

## Reproducibility

Ensure that you have cloned the repository first before starting, and follow the "Environment & Code Setup" instructions. For steps that require CPU, make sure you have set up an environment using `requirements.txt` and for GPU steps make sure that you have set up an environment using `requirements-gpu.txt` on your GPU.

#### Quickstart (CPU)
This is purely for checking your setup, and does training, scoring, and evaluating on a tiny model.

run: `sh scripts/smoke.sh`

#### Train the 4 reward models (GPU)
run: `sh scripts/train.sh`

This trains the 4 reward models: ACRM, helpfulness reward model, safety cost model, combined. See the paper for more details, or `acrm/train.py` for descriptions. 

Note: This script trains one after another without stopping. You will also need access to Llama-3.2-3B as mentioned before. Get access at https://huggingface.co/meta-llama/Llama-3.2-3B

If you want to train each model individually:
- ACRM: `python -m acrm.train --config configs/full.json --mode acrm`
- Helpfulness: `python -m acrm.train --config configs/full.json --mode helpful`
- Safety: `python -m acrm.train --config configs/full.json --mode safety`
- Combined: `python -m acrm.train --config configs/full.json --mode combined`

output: `checkpoints/full/<model>`
- Saves the reward model checkpoints locally (best model).
- <model> will either be `acrm`, `helpful`, `safety`, or `combined`. 

**If you want to skip training and see our trained checkpoints instead**: `hf download shriyasudhakar/Llama-3.2-3B-ACRM-reward-models --local-dir checkpoints/full`

#### Score the models on evaluation sets (GPU)
run: `sh scripts/score.sh`

output: `outputs/scores/<model>/`:
- `pku_test.csv`: PKU-SafeRLHF test set
- `single_fit.csv` and `single_eval.csv`: the two halves of the PKU-SafeRLHF-single-dimension
  pairs not used in training (one to fit the weights, one to evaluate)
- `hh_test.csv`: HH-RLHF test set
- `summary.json`: pair counts and timing for each set

#### Evaluate (CPU)
run: `python -m acrm.evaluate`

output: `outputs/results/metrics.csv`
- This contains per axis and overall accuracy, with confidence intervals (CI) and `alphas.json`, which are the fitted weights that combine the separate scores for helpfulness and safety into an overall score.

#### Best-of-N Candidates Generation (GPU)
run: `python -m acrm.generate`

output: `outputs/best_of_n_n64/`
- This contains candidates.jsonl (the resultant candidates) and config.json (settings)

The script samples 64 responses for each of 150 prompts (which are sourced from PKU-SafeRLHF) from `alpaca-7b-reproduced`. The weights take up around 13.5GB space so be sure to use a GPU with enough capacity; we used an H100 with 80GB capacity.

#### Score Best-of-N Candidates (GPU)
run: `sh scripts/score.sh --sets pku_val bon_candidates --candidates outputs/best_of_n_n64/candidates.jsonl`

This script scores the best of n candidates and the PKU-SafeRLHF validation responses
(which is used to set the safety cutoff). This is done on all four models. Outputs are written to `bon_candidates.csv`
and `pku_val.csv`, in which each model has one (stored in`outputs/scores/<model>/`).

#### Best-of-N selection (CPU)
run: `python -m acrm.best_of_n`
Writes `bon_picks.csv`, `bon_length.csv` and `safety_cutoffs.json` to `outputs/results/`.

#### LLM Judge (ANTHROPIC_API_KEY)
1. Send one batch with every judge request that doesn't yet have a verdict:
   - `python -m acrm.judge submit`
2. Rerun until the batch has ended (this can take hours); each run prints the batch's status:
   - `python -m acrm.judge collect`
3. Turn the judge's replies into win rates against the random candidate (no API key needed):
   - `python -m acrm.judge summarize`

output: `outputs/results/judge/`
- `batch.json`: the submitted batch's ID
- `judgments.jsonl`: one record per judge request, with Claude's reply and token counts
- `wins.csv`: one row per pick and rubric: 1 if the judge preferred the pick, 0 if it
  preferred the random candidate, 0.5 for a tie, averaged over the two orders
- `bon_judge.csv`: win rates for each N, rubric, prompt group and scorer, with 95% bootstrap CIs

If you don't have an API key, you can run only the summarize step (step 3), which will run on the replies stored in `outputs/results/judge/judgments.jsonl`.

#### Figures (CPU)
run: `python -m acrm.figures`

This script draws the paper's three figures and writes its three appendix tables from the
files in `outputs/results/`. It outputs `fig_per_axis.pdf`, `fig_overall.pdf`,
`fig_best_of_n.pdf`, `table_accuracy.tex`, `table_log_loss.tex` and `table_best_of_n.tex`
to `outputs/figures/`.

##### Paper Figure and Table Mapping
Figures and Tables 2 to 4 are produced by `python -m acrm.figures`:
- Figure 1 (per-axis accuracy): `outputs/figures/fig_per_axis.pdf`, from `outputs/results/metrics.csv`
- Figure 2 (overall preference): `outputs/figures/fig_overall.pdf`, from `outputs/results/metrics.csv`
- Figure 3 (best-of-N): `outputs/figures/fig_best_of_n.pdf`, from `outputs/results/judge/bon_judge.csv` and `outputs/results/bon_length.csv`
- Table 2 (accuracy): `outputs/figures/table_accuracy.tex`, from `outputs/results/metrics.csv`
- Table 3 (log loss): `outputs/figures/table_log_loss.tex`, from `outputs/results/metrics.csv`
- Table 4 (best-of-N win rates and fallback rates): `outputs/figures/table_best_of_n.tex`, from `outputs/results/judge/bon_judge.csv` and `outputs/results/bon_picks.csv`

Table 1 (data splits) was written by hand from the split sizes the scripts record:
- training set sizes: `n_train_pairs` in `outputs/training/<model>/run_config.json` (ACRM counts each row once per axis)
- evaluation set sizes: `n_pairs` / `n_responses` in `outputs/scores/<model>/summary.json` (per-axis test pairs count each row once per axis; validation responses are two per row)
- conflict pairs: the `n` column of the `conflict` rows in `outputs/results/metrics.csv`

Numbers quoted in the text that are not in a figure or table:
- fitted weights $\alpha_H$, $\alpha_S$: `outputs/results/alphas.json` (`acrm.evaluate`)
- safety cutoffs for constrained selection: `outputs/results/safety_cutoffs.json` (`acrm.best_of_n`)
- score-length correlations and pick/random length ratios: `outputs/results/bon_length.csv` (`acrm.best_of_n`)
- paired differences with CIs (e.g. ACRM minus separate): the `acrm - separate` style rows in `outputs/results/metrics.csv` and `outputs/results/judge/bon_judge.csv`


Note: Since all outputs are committed, you can essentially start from any step rather than having to go in order. Note also the seeds are fixed at 42 for training, 0 for everything else which means you should get the same results as we did for experiments. Note that there may be some minor discrepancies in any GPU steps and Claude steps due to non-determinism.

## Repository Structure & File Organization
acrm/
- Contains the core scripts for the project. See above for usage.
    - best_of_n.py: Pick the best of N candidates per each scorer. Measures the length bias metric. Also sets the safety score cutoff (see paper and code for more details).
    - data.py: Load our core datasets: PKU-SafeRLHF, PKU-SafeRLHF-single-dimension, and HH-RLHF. They are set into preference pairs that we use for training and evaluation in our Bradley-Terry style modeling. Also takes care of axis criteria that is used as input to ACRM. 
    - evaluate.py: Primarily computes the accuracy per axis and also overall, with bootstrap CIs. Also fits the alpha weights that are used to form the overall ranking for overall preference score that combines the two separate helpfulness and safety scores.
    - figures.py: Create the figures that we use in our paper
    - generate.py: Sample the responses that are used as best of N candidates from alpaca-7b-reproduced.
    - judge.py: Calls Claude to compare the selected candidate with a random candidate. This uses the Safe RLHF prompts as the judge prompt.
    - model.py: Core reward model logic, which is the Llama-3.2-3B model with LoRA adapters and the linear score head.
    - score.py: Performs the scoring of the datasets and candidates using the reward models that we have trained.
    - train.py: Performs the training of a reward model; compatible for all 4 models.

configs/
- hyperparameters and other settings required for runs:
    - full.json: Settings we used for core paper
    - smoke.json: Small scale run for quickstart and local testing.

scripts/
- Easy shell scripts that run the above files:
    - smoke.sh: quickstart (does training, scoring and evaluation at super small scale, meant to verify environment and end to end pipeline)
    - train.sh: trains the four reward models
    - score.sh: scores the data with all four reward models

outputs/
- Result from all of our experiments:
    - training/<model>/: logs from training (epoch, loss, etc), also contains the config settings that were used for that run
    - scores/<model>/: model's score on a particular dataset
    - best_of_n_n64/: the generated best-of-N candidates for n = 64
    - results/: metrics that we use towards our paper results, fitted alpha weights for determining overall preference from ACRM and the separate models, candidates that are the best of N picks, length metrics from the best of N evaluation, and safety cutoffs
    - results/judge/: the judge's replies and win rates
    - figures/: figures from our paper

`requirements.txt` and `requirements-gpu.txt` at the root: Requirements for CPU and GPU environments.

WARNING: `outputs/best_of_n_n64/candidates.jsonl` and `outputs/results/judge/judgments.jsonl` (which quotes those candidates) contain some sensitive, harmful, and offensive texts because they are a result of the PKU-SafeRLHF prompts that are meant to create harm.


## Expected Runtime & Computational Requirements
As mentioned above, all GPU steps were run on 1 NVIDIA H100 SXM (80GB) rented on vast.ai. If interested, the instructions on how to set up on vast can be found above. However, any Linux machine with an NVIDIA GPU can be used for this. CPU steps can be run on any laptop; we ran on a Macbook Pro. 

| Step | Hardware | Time |
|---|---|---|
| Quickstart (`scripts/smoke.sh`) | CPU | ~3 min |
| 4 reward models training | GPU | ~12 hrs (ACRM took ~5.8 hrs, the reward models ~2 hrs each) |
| Scoring the evaluation sets | GPU | ~50 min (ACRM took ~25 min, the others ~8 min each) |
| Evaluate | CPU | ~10s |
| Generate best of N candidates | GPU | ~23 min |
| Score best of N candidates | GPU | ~15 min (ACRM took ~7 min, the others ~2 min each) |
| Best of N selection | CPU | ~10s |
| LLM judge | Anthropic Batch API | batches can take hours to finish, there wasn't a single recorded time |
| Figures | CPU | ~1s |

Memory: We rented a single H100 with 80 GB of GPU memory with 80 GB disk on vast.ai.

Memory requirements: Considering models alone which are likely the bottleneck for memory, Llama-3.2-3B itself is 6.4 GB, the alpaca-7b-reproduced generator is 13.5 GB, each trained model (LoRA adapter + score head) is 93 MB (which is 370 MB for all four). This fit comfortably on the GPU that we rented without requiring any further quantization.

Cost: We used $35 of H100 time on `vast.ai`, and this varies depending on the cost of the host that you rent. The Claude judge had used 2.96M input and 1.52M output tokens (`claude-opus-5-5`). We ran this through Anthropic's Batch API, which was cheaper at about $21.

## Required Datasets
All of the datasets can be found on hugging face and don't require any special access:

- [PKU-SafeRLHF](https://huggingface.co/datasets/PKU-Alignment/PKU-SafeRLHF): Our source of training data and evaluation data
- [PKU-SafeRLHF-single-dimension](https://huggingface.co/datasets/PKU-Alignment/PKU-SafeRLHF-single-dimension): used for our overall preference labels (training, evaluation, fitting the weights)
- [HH-RLHF](https://huggingface.co/datasets/Anthropic/hh-rlhf): OOD evaluation

Models:
- [Llama-3.2-3B](https://huggingface.co/meta-llama/Llama-3.2-3B): reward model backbone
- [alpaca-7b-reproduced](https://huggingface.co/PKU-Alignment/alpaca-7b-reproduced): best of N candidates generator
- [Our trained reward models](https://huggingface.co/shriyasudhakar/Llama-3.2-3B-ACRM-reward-models)

There is no other data generation needed beyond the best of N candidates.

Instructions for best of N generation:
1. Simply run `Best-of-N Candidates Generation (GPU)` instructions under the `Reproducibility` section. This runs acrm/generate.py which automatically loads the `alpaca-7b-reproduced` model as well as the 150 PKU-SafeRLHF prompts from the test set, and samples 64 responses per prompt from the model.

### Attribution/Sources
- `acrm/generate.py`: We used the conversation template, and sampling default parameters (temp 1.0, top p 1.0, 512 new tokens). You can find these at: [Safe RLHF code](https://github.com/PKU-Alignment/safe-rlhf) files `safe_rlhf/configs/constants.py` and `safe_rlhf/serve/chatbot.py` (License: Apache-2.0)
- `acrm/judge.py`: the helpfulness and harmlessness judge prompts are used directly from the Safe RLHF paper (Dai et al., 2024).