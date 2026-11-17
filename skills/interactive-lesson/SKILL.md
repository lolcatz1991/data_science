---
name: interactive-lesson
description: Turn a learning source (YouTube video, web article, blog post, paper, PDF, lecture notes, or just a topic) into a hands-on interactive marimo teaching notebook with custom anywidgets, reactive plots, sliders, simulations, sandboxes, and quizzes. Use this whenever the user shares a link or file and says things like "teach me this", "make a notebook for this video", "help me understand this paper interactively", "build an explorable explanation", "interactive tutorial", or wants to learn/teach a concept (math, ML, stats, physics, algorithms, finance...) through play rather than reading — even if they don't say "marimo" or "anywidget".
---

# Interactive Lesson

Turn something the user wants to learn into an **explorable explanation**: a marimo
notebook where every core idea is something you can *touch*: drag, paint, slide,
simulate, guess. Think Bret Victor / Distill / 3Blue1Brown / Nicky Case, in a notebook.

The bar is not "a notebook with some plots". The bar is: a learner who never saw the
source walks away with intuition they could not have gotten from reading it.

## Workflow

### 1. Get the source content

Read the actual source; don't build from the title alone. The source's own examples,
analogies and order are the backbone of the lesson.

```bash
bash <skill-dir>/scripts/fetch_source.sh "<url-or-path>" /tmp/opencode/lesson_source.txt
```

Handles YouTube (title, chapters, description, transcript), PDFs (local or URL), web
pages (trafilatura → markdown), and local files. All network calls time out. If it
fails, fall back to WebFetch / Read, or ask the user for a summary. If the user gave only
a topic, use your own knowledge and say so.

Pass long sources to a subagent to summarize. Short ones you can read directly.

### 2. Extract a lesson plan (before writing any code)

From the source, write down:

- **Core concepts** (usually 3–7), in the source's order.
- **The source's own examples & analogies** (e.g. "the mean is where a seesaw balances",
  "coin-toss game"). Reuse these; they connect the notebook to what the user watched.
- **Formulas** worth showing.
- **Misconceptions** the source addresses (or common ones it doesn't).
- **The "aha"** for each concept: what should click?

Then, for each concept, pick an **interaction** that makes the aha happen (see the
pattern menu below). Briefly share the plan with the user (a short table: section →
interaction) and proceed unless they object. Don't wait for approval on obvious plans.

### 3. Connect to / start the notebook

Use the **marimo-pair** skill to run code in the live kernel and create cells via
`marimo._code_mode`. If the user has no running notebook, start one per marimo-pair
instructions (create `<topic_slug>.py`). Don't hand-edit the `.py` while a session is live.

Install packages through `ctx.packages.add(...)`. A typical set: `numpy`, `pandas`,
`altair`, `anywidget`, `traitlets`, plus domain ones (`scipy`, `scikit-learn`,
`sympy`, `networkx`, `torch` only if really needed).

### 4. Build section by section

Build in batches (one section per `cm.get_context()` call), run cells, and check
for errors (`c.errors`, `c.status`) before moving on. Batching keeps failures local
and lets the user watch it grow. For large builds, write the cell list in a Python
file under `/tmp/opencode/` and pass that file to `execute-code.sh`, so shell quoting never bites.

Each concept section follows this rhythm:

1. **Hook/explanation**: short markdown (hidden code), with the formula and the source's analogy.
2. **Primary interaction**: an anywidget or mo.ui-driven plot. This is the star.
3. **Linked readout**: Python reacts to the widget value (stats, a second chart, a `mo.stat` row).
4. **"Try this" callout**: 2–3 concrete experiments that lead to the aha.

Close the notebook with a **sandbox** (free play), a **quiz/challenge** with
self-checking feedback, and a **recap table**.

### 5. Verify & hand over

- Every cell runs without errors; check computed values against known truths
  (e.g. normal kurtosis = 3, a fair coin has p = 0.5).
- Send a `mo.status.toast(...)` when done.
- Summarize for the user: sections, what to drag first, and ideas for extensions.

## Interaction pattern menu

Pick the pattern that matches the *shape of the idea*, not just "add a slider".
Aim for at least **2 custom anywidgets** per lesson; mo.ui + altair covers the rest.

| Idea type | Pattern | Example |
|---|---|---|
| Quantity as balance/equilibrium | **Draggable objects** on a canvas, the system re-settles | seesaw mean, center of mass, supply/demand |
| Distribution / function shape | **Paint-a-shape**: draw bars/curve with the mouse | draw a PDF → see moments; draw a signal → see FFT |
| Parameter sensitivity | **Linked sliders → morphing plot** with a ghost of the previous state | learning rate on gradient descent |
| Randomness / law of large numbers | **Simulation with play/step/reset**, animated in JS | coin flips, random walks, Monte Carlo π |
| Algorithms | **Stepper widget**: step-by-step state with highlighted changes | sorting, BFS, backprop, k-means iterations |
| Geometry / linear algebra | **Draggable vectors/points** in an SVG plane | dot product, matrix transforms, eigenvectors |
| Fitting / estimation | **Click to add data points**, model refits live | regression, overfitting, KNN boundaries |
| Comparisons | **Small multiples + legend highlight**, normalized to isolate one difference | same mean/variance, different kurtosis |
| Intuition check | **Predict-then-reveal**: commit a guess *before* seeing the answer | "where will the mean land?" |
| Decomposition | **Contribution bars**: show each element's share of a total | per-point (x−μ)³ contributions |
| Recall | **Self-scoring quiz** with `mo.ui.dictionary` + reveal switch | read-the-shape quiz |

Creative boosts worth reaching for:
- **Predict first**: ask for a guess (slider/dropdown) *before* revealing the plot; show error.
- **Games & stakes**: frame concepts as a bet, a challenge, or a high score (the source often does this).
- **Ghost trails**: keep the previous state faintly visible so changes are perceivable.
- **Break it**: include a button/preset that produces an edge case (outlier, divergence, degenerate input).
- **Real data**: use an open dataset (vega_datasets, sklearn datasets, seaborn data URLs) to ground at least one section.
- **Dual representations**: the same thing as picture + formula + number, all linked.

See `references/anywidget-patterns.md` for tested widget templates (draggable SVG
canvas, painter, animated simulator, stepper) and marimo integration details.
Read it before writing your first widget.

## Craft rules (why they matter)

- **Wrap widgets with `mo.ui.anywidget(...)`** and read `.value` (a dict of traits) in
  another cell. This makes Python cells react to the widget.
- **Call `model.save_changes()` on pointer-up, not on every mousemove** (`model.set` locally
  while dragging). Otherwise each pixel of motion re-runs the downstream cells and the UI lags.
- **Do the cheap math in JS, the real math in Python.** Instant feedback while dragging
  comes from JS; authoritative stats, charts, and fitting happen in Python after release.
- **Use the source's notation and vocabulary.** If the video says "μ", don't switch to "x̄".
- **Use private `_names`** for intermediates; give public names only to things other cells read.
  Name cells (`name=`) for key widgets/charts.
- **Hide code on prose cells** (`hide_code=True`) and keep the code visible on widget and plot cells, so
  curious learners can read it.
- **Keep it self-contained.** Generate data in-notebook or load public URLs, with no `/tmp` paths.
- **Use a consistent color language** across the notebook (e.g. negative = blue, positive = orange,
  key quantity = red), and say once what it means.
- **Use altair `width="container"`** for single charts. Use fixed widths inside `vconcat`/`facet`.
- **Avoid exact-equality surprises in quizzes**: compute the "truth" with the same function
  the notebook teaches, and bucket it with tolerant thresholds.

## Example (abridged)

Input: YouTube "Mean, Variance, Skewness, and Kurtosis" (Serrano Academy × DeepLearning.AI).

Plan → built notebook:
1. Mean = balance point → **draggable seesaw anywidget** (pivot at mean) + per-point contribution bars for moments 1–4.
2. Variance → **coin-toss game** sliders (stakes, p, rounds) + replay button → cumulative bankroll lines.
3. Skewness → distribution family dropdown + shape slider → histogram with mean/median/mode + "where E[z³] comes from" bars.
4. Kurtosis → standardized distributions overlaid, legend-highlight, log-scale switch, z⁴·f(z) integrand chart.
5. Sandbox → **paint-your-own-distribution anywidget** with presets → live four-moment `mo.stat` row + challenges.
6. Quiz → mystery histograms, dropdown guesses, reveal switch, score.
