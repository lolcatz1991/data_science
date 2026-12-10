# Data Science, the visual way

I'm a visual learner. I like to **tinker** — poke at the data, drag the points, watch the
numbers move — and I learn best from **great creators on YouTube**, whose explanations I
turn into interactive notebooks.

This repository is a collection of [marimo](https://marimo.io) notebooks that take
concepts from data science, statistics, and machine learning and make them *touchable*.
Each notebook pairs a short, well-explained idea (often lifted from a YouTube video I
loved) with live, interactive widgets so you can build intuition by playing, not just by
reading.

## Quick start

Spin the whole project up in one command:

```bash
uvx marimo edit
```

That's it — marimo will open the notebooks in your browser and you can start exploring.

Prefer to just browse? Install the **marimo glance** browser plugin and point it at this
repo to look through the notebooks without cloning anything.

## Notebooks

### `statistics/` — core ideas of probability and inference

- `logarithms.py` — The logarithm, the explanation you never got
- `mean_variance_skewness_kurtosis.py` — Mean, Variance, Skewness & Kurtosis
- `entropy.py` — Entropy, explained by playing with it
- `bayes_theorem_geometry.py` — Bayes' theorem, the geometry of changing beliefs
- `hypothesis_testing.py` — Hypothesis testing, explained interactively
- `p_values.py` — p-values: what they are and how to interpret them
- `logistic_regression.py` — Logistic regression: odds, odds ratios, maximum likelihood, McFadden R², deviance
- `bootstrap.py` — Bootstrap resampling: one sample, many universes
- `monte_carlo.py` — Monte Carlo simulation: a time machine made of random numbers
- `inspection_paradox.py` — Statistical paradoxes: the inspection paradox
- `optimizers_curse.py` — The Optimizer's Curse

### `probabilistic_models/` — Bayesian and generative models

- `bayesian_statistics.py` — Bayesian regression: same model, a new way to express uncertainty
- `mcmc.py` — MCMC: a walker in the dark exploring a mountain range
- `gaussian_mixtures.py` — Gaussian Mixture Models, by hand: watch EM think
- `gaussian_processes.py` — Gaussian Processes: distributions over *functions*
- `mixed_models.py` — Mixed models, explained by touching them

### `causal_and_survival/` — causal reasoning and time-to-event

- `dags_data_analysis.py` — How DAGs change the eight steps of data analysis
- `survival_analysis.py` — Survival analysis: how long until it happens?
- `cox_proportional_hazards.py` — The Cox proportional hazards model, explained interactively

### `machine_learning/` — features, factorization, and models

- `decision_trees.py` — Decision trees: Gini, regression trees, missing data, cost complexity pruning
- `scaling.py` — Feature scaling: why it matters and which scaler to choose
- `gradient_boosting.py` — Gradient Boost for regression and classification, step by step
- `matrix_factorization.py` — Matrix Factorization: factoring the unfactorable
- `random_forests.py` — Random forests: bootstrapping, OOB error, proximities, imputation and MDS clustering
- `svd_image_compression.py` — Singular Value Decomposition (SVD) & Image Compression
- `support_vector_machines.py` — Support Vector Machines: margins, soft margins, polynomial and RBF kernels
- `gliner_encoder_classification.py` — GLiNER encoder classification
- `three_line_algorithm.py` — AI lost to a 3-line algorithm: PID vs. neural networks
- `xgboost_explained.py` — XGBoost, built by hand: similarity, gain, pruning, Taylor math, and real churn data
- `conformal_prediction.py` — Conformal prediction: prediction sets with a coverage guarantee for any model

### `deep_learning/` — neural networks, in learning order

Based on the StatQuest neural networks playlist. The numbers give the order; each notebook builds on the previous one.

- `01_neural_network_basics.py` — How a network bends activation functions into a squiggle (softplus, ReLU)
- `02_chain_rule_and_gradient_descent.py` — The chain rule and gradient descent, step by step
- `03_backpropagation.py` — Backpropagation for every weight and bias, then the same network in PyTorch
- `04_softmax_and_cross_entropy.py` — Multiple inputs and outputs, ArgMax, SoftMax and cross entropy
- `05_convolutional_neural_networks.py` — CNNs: filters, feature maps, max pooling, O vs X
- `06_rnn_and_lstm.py` — Recurrent networks, vanishing/exploding gradients, LSTMs (numpy and PyTorch)
- `07_word_embeddings_seq2seq_attention.py` — Word2Vec, encoder-decoder models and attention (numpy and PyTorch)
- `08_transformers.py` — Positional encoding, self-attention matrix math, decoder-only and BERT-style models, a tiny ChatGPT in PyTorch
- `09_reinforcement_learning_and_rlhf.py` — Policy gradients with the StatSquatch, and RLHF with a reward model
- `contrastive_learning_simclr.py` — Contrastive learning & SimCLR: contrastive, triplet and InfoNCE losses, plus a tiny SimCLR in numpy

The notebooks marked PyTorch install the CPU build of `torch` on first launch (a few hundred MB).

### `sequences_and_time_series/` — patterns in ordered data

- `matrix_profile.py` — STUMPY & matrix profiles: find the repeats and the weirdos
- `prefixspan.py` — PrefixSpan sequential pattern mining
- `cpt_sequence_prediction.py` — Compact Prediction Tree sequence prediction

### `optimization_and_algorithms/`

- `linear_programming.py` — Intro to Linear Programming: the carpenter's problem
- `shortest_paths.py` — Google Maps is unreasonably fast: shortest paths
- `bayesian_optimization.py` — Bayesian optimization: sausage plots, and where to look next

### `data_wrangling/` — querying and cleaning data

- `sql_basics.py` — SQL basics, explained by touching it
- `splink_record_linkage.py` — Rapid deduplication & fuzzy matching (Fellegi-Sunter)

## How it's built

Every file in this repo is a [marimo](https://marimo.io) notebook (a `.py` file that
runs as an app). Open any single notebook directly with:

```bash
uvx marimo edit <folder>/<notebook>.py
```

Many notebooks embed the YouTube video they're based on, so you can watch and play at
the same time.

## Create your own notebook

The notebooks are made with the [`interactive-lesson`](skills/interactive-lesson/SKILL.md)
agent skill. It turns a video, article, paper, or topic into an interactive marimo
notebook. To use it, copy the skill into the skills folder of your coding agent, for example:

```bash
cp -r skills/interactive-lesson ~/.agents/skills/      # generic / OpenCode
cp -r skills/interactive-lesson ~/.claude/skills/      # Claude Code
```

Then ask the agent, for example: "Teach me this video interactively: <url>".

## Credits

Built on the explanations of many wonderful YouTube creators — each notebook credits its
source video inside. 
