import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")


@app.cell
def imports():
    import marimo as mo
    import numpy as np
    import pandas as pd
    import altair as alt
    import anywidget
    import traitlets
    from sklearn.ensemble import RandomForestClassifier

    return RandomForestClassifier, alt, anywidget, mo, np, pd, traitlets


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Conformal prediction: teach your model to say "I'm not sure"
    *An interactive companion to Nate Rosidi's KDnuggets article
    [**"Can Your Model Admit When It's Unsure? A Guide to Conformal Prediction"**](https://www.kdnuggets.com/a-guide-to-conformal-prediction).*

    > A 51% prediction and a 99% prediction look identical once only the top label survives.

    Conformal prediction wraps **any** trained model. It changes a single answer into a **set of plausible
    answers**, with a coverage rate that you choose in advance and that is **provably** correct. The model does not change.

    We follow the article: **the single confident answer** → **why probabilities are not probabilities** →
    **split conformal, step by step** → **prediction sets** → **the guarantee** → **common mistakes** →
    **from review sets to a movie verdict**.

    **The toy problem.** The article classifies Rotten Tomatoes reviews. Here we use a small 2D version that you can see:
    each dot is a movie with two features, and the label is its Tomatometer status. A random forest
    (the model in the article) is the classifier.

    **Color language used throughout**

    | colour | meaning |
    |---|---|
    | <span style="color:#4e79a7">■</span> blue / <span style="color:#b07aa1">■</span> purple / <span style="color:#59a1a0">■</span> teal | the classes Rotten / Fresh / Certified-Fresh |
    | <span style="color:#59a14f">■</span> green | a set with **one** label (a confident call) |
    | <span style="color:#f28e2b">■</span> orange / <span style="color:#e15759">■</span> red | a set with **two** / **three** labels (ambiguous) |
    | <span style="color:#9e9e9e">■</span> grey | an **empty** set |
    | <span style="color:#222">━</span> black dashed | the target $1-\alpha$ or a threshold |
    """)
    return


@app.cell
def toy_data(RandomForestClassifier, np):
    # Three overlapping classes in 2D. Certified-Fresh is more spread out, so it is harder.
    CLASS_NAMES = ["Rotten", "Fresh", "Certified-Fresh"]
    CLASS_COLORS = ["#4e79a7", "#b07aa1", "#59a1a0"]
    SET_COLORS = {0: "#9e9e9e", 1: "#59a14f", 2: "#f28e2b", 3: "#e15759"}
    CENTERS = np.array([[-1.6, -0.6], [1.6, -0.6], [0.0, 1.9]])
    SPREADS = np.array([1.0, 1.0, 1.5])
    BOUNDS = [-5.0, 5.0, -4.0, 5.5]

    def sample_movies(n, rng, shift=0.0, extra_noise=0.0):
        """Draw n labelled movies. shift / extra_noise simulate drift in production data."""
        _y = rng.integers(0, 3, n)
        _X = CENTERS[_y] + rng.normal(size=(n, 2)) * (
            SPREADS[_y][:, None] + extra_noise
        )
        _X[:, 0] += shift
        return _X, _y

    _rng = np.random.default_rng(7)
    X_train, y_train = sample_movies(800, _rng)
    # A large pool of held-out movies: the first 500 are the calibration set, the rest the test set
    X_pool, y_pool = sample_movies(6000, _rng)
    y_cal = y_pool[:500]
    X_test, y_test = X_pool[500:], y_pool[500:]

    # Step 1 + 2 of split conformal: train the model on the training set only
    model = RandomForestClassifier(n_estimators=200, min_samples_leaf=5, random_state=2)
    model.fit(X_train, y_train)
    p_pool = model.predict_proba(X_pool)
    p_cal, p_test = p_pool[:500], p_pool[500:]
    return (
        BOUNDS,
        CLASS_COLORS,
        CLASS_NAMES,
        SET_COLORS,
        X_test,
        model,
        p_cal,
        p_pool,
        p_test,
        sample_movies,
        y_cal,
        y_pool,
        y_test,
    )


@app.cell
def conformal_helpers(np):
    def nonconformity(probs, y):
        """Score = 1 - predicted probability of the true class. High = the model was surprised."""
        return 1 - probs[np.arange(len(y)), y]

    def conformal_qhat(scores, alpha):
        """Empirical quantile at level ceil((n+1)(1-alpha))/n (the finite-sample correction)."""
        _n = len(scores)
        _level = np.ceil((_n + 1) * (1 - alpha)) / _n
        if _level > 1:
            return (
                np.inf
            )  # too few calibration points: the set must contain every label
        return float(np.quantile(scores, _level, method="higher"))

    def prediction_sets(probs, q_hat):
        """Boolean matrix: label k is in the set if its score 1 - p_k is at or below q_hat."""
        return (1 - probs) <= q_hat

    return conformal_qhat, nonconformity, prediction_sets


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1 · The trouble with a single confident answer

    A model that must output one label still has to pick something. Below are six test movies and the label
    that `model.predict` returns. Downstream code reads that label and moves on.

    **Your task:** select the predictions that you think are **wrong**. Then reveal the hidden probabilities and the truth.
    """)
    return


@app.cell
def single_answer_pick(CLASS_NAMES, np, p_test, y_test):
    # Three very confident and three borderline test points; at least some borderline ones are wrong
    _conf = p_test.max(1)
    _pred = p_test.argmax(1)
    _sure = np.where(_conf > 0.97)[0][:3]
    _unsure_wrong = np.where((_conf < 0.55) & (_pred != y_test))[0][:2]
    _unsure_right = np.where((_conf < 0.55) & (_pred == y_test))[0][:1]
    demo_idx = np.array(
        [
            _sure[0],
            _unsure_wrong[0],
            _sure[1],
            _unsure_right[0],
            _unsure_wrong[1],
            _sure[2],
        ]
    )
    demo_labels = [
        f"Movie {k + 1}: predicted {CLASS_NAMES[_pred[i]]}"
        for k, i in enumerate(demo_idx)
    ]
    return demo_idx, demo_labels


@app.cell
def single_answer_ui(demo_labels, mo):
    wrong_guess = mo.ui.multiselect(
        options=demo_labels, label="Which predictions are wrong?"
    )
    reveal_single = mo.ui.run_button(label="Reveal probabilities and truth")
    mo.vstack(
        [
            mo.md("\n".join(f"- {s}" for s in demo_labels)),
            mo.hstack([wrong_guess, reveal_single], justify="start"),
        ]
    )
    return reveal_single, wrong_guess


@app.cell
def single_answer_reveal(
    CLASS_NAMES,
    demo_idx,
    demo_labels,
    mo,
    p_test,
    pd,
    reveal_single,
    wrong_guess,
    y_test,
):
    mo.stop(
        not reveal_single.value,
        mo.md(
            "_Commit to a guess first. Notice that the labels alone give you nothing to go on._"
        ),
    )
    _rows = []
    _hits = 0
    for _label, _i in zip(demo_labels, demo_idx):
        _wrong = p_test[_i].argmax() != y_test[_i]
        _hits += _wrong == (_label in wrong_guess.value)
        _rows.append(
            {
                "movie": _label.split(":")[0],
                "predicted": CLASS_NAMES[p_test[_i].argmax()],
                "top probability": f"{p_test[_i].max():.0%}",
                "all probabilities": " / ".join(f"{p:.2f}" for p in p_test[_i]),
                "truth": CLASS_NAMES[y_test[_i]],
                "correct?": "❌" if _wrong else "✅",
            }
        )
    mo.vstack(
        [
            mo.ui.table(pd.DataFrame(_rows), selection=None),
            mo.md(f"""
    You classified **{_hits} / 6** correctly. The wrong predictions all sit near 50%, but the single label hid that.
    **A 51% call and a 99% call looked the same.** Conformal prediction gives "not sure" a concrete form:
    *a prediction set with more than one label*.
    """),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2 · Why predicted probabilities are not real probabilities

    The usual fix is to read the model's own confidence: a softmax output, a vote fraction, a `predict_proba`.
    The problem: **these numbers are not calibrated by default.**
    Guo et al. (2017) showed that modern neural networks are often **overconfident**. Niculescu-Mizil & Caruana
    (2005) found that random forests push probabilities **away from 0 and 1**.

    Below, a *temperature* $T$ distorts the forest's probabilities, $p_k \propto p_k^{1/T}$.
    $T<1$ makes the model overconfident, $T>1$ underconfident. The ranking of the labels does not change, so the accuracy does not change.

    **Try this**
    1. Set $T = 0.3$. The model now reports ~95% confidence, but it is right much less often. The bars fall below the diagonal.
    2. Watch the last two numbers. The **conformal coverage stays near 90%** for every $T$. Only the set size changes.
    3. Platt scaling or isotonic regression could fix the diagonal *on average*, without a finite-sample guarantee. Conformal prediction gives a guarantee on coverage.
    """)
    return


@app.cell
def temperature_ui(mo):
    temperature = mo.ui.slider(
        0.2, 3.0, step=0.1, value=1.0, label="Temperature T", show_value=True
    )
    temperature
    return (temperature,)


@app.cell
def calibration_view(
    alt,
    conformal_qhat,
    mo,
    nonconformity,
    np,
    p_cal,
    p_test,
    pd,
    prediction_sets,
    temperature,
    y_cal,
    y_test,
):
    def _temper(p, t):
        _q = np.power(np.clip(p, 1e-12, 1), 1 / t)
        return _q / _q.sum(1, keepdims=True)

    _pc, _pt = _temper(p_cal, temperature.value), _temper(p_test, temperature.value)
    _conf, _correct = _pt.max(1), (_pt.argmax(1) == y_test)

    # Reliability diagram: bin by reported confidence, compare with observed accuracy
    _bins = np.linspace(1 / 3, 1, 9)
    _which = np.clip(np.digitize(_conf, _bins) - 1, 0, len(_bins) - 2)
    _rel = (
        pd.DataFrame({"bin": _which, "conf": _conf, "acc": _correct})
        .groupby("bin")
        .agg(confidence=("conf", "mean"), accuracy=("acc", "mean"), n=("acc", "size"))
        .reset_index()
    )
    _diag = pd.DataFrame({"x": [1 / 3, 1], "y": [1 / 3, 1]})
    _chart = (
        alt.Chart(_diag)
        .mark_line(strokeDash=[5, 4], color="#222")
        .encode(x="x:Q", y="y:Q")
        + alt.Chart(_rel)
        .mark_bar(color="#b07aa1", opacity=0.7, size=22)
        .encode(
            x=alt.X(
                "confidence:Q",
                title="reported confidence (top probability)",
                scale=alt.Scale(domain=[0.3, 1]),
            ),
            y=alt.Y(
                "accuracy:Q", title="observed accuracy", scale=alt.Scale(domain=[0, 1])
            ),
            tooltip=["confidence:Q", "accuracy:Q", "n:Q"],
        )
    ).properties(
        width="container",
        height=260,
        title="Reliability diagram (perfect calibration = dashed diagonal)",
    )

    # Conformal on the distorted probabilities, alpha = 0.1
    _q = conformal_qhat(nonconformity(_pc, y_cal), 0.1)
    _sets = prediction_sets(_pt, _q)
    _cov = _sets[np.arange(len(y_test)), y_test].mean()
    mo.vstack(
        [
            mo.hstack(
                [
                    mo.stat(f"{_conf.mean():.1%}", label="average reported confidence"),
                    mo.stat(f"{_correct.mean():.1%}", label="actual accuracy"),
                    mo.stat(f"{_cov:.1%}", label="conformal coverage (target 90%)"),
                    mo.stat(f"{_sets.sum(1).mean():.2f}", label="average set size"),
                ]
            ),
            _chart,
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3 · How split conformal prediction works

    1. **Split** the labelled data into a training set and a separate **calibration set** (here: 500 movies).
    2. **Train** the model on the training set only.
    3. On the calibration set, compute a **nonconformity score** for every example, how far the model was from being right:
    $$s_i = 1 - \hat p(y_i \mid x_i).$$
    4. Take the empirical quantile $\hat q$ of the scores at level $\lceil (n+1)(1-\alpha) \rceil / n$.

    To predict, put every label $k$ with $1 - \hat p(k\mid x) \le \hat q$ (that is, $\hat p(k\mid x) \ge 1-\hat q$) in the set.

    **Predict first.** Each dot below is one calibration movie at its score $s_i$. Drag the threshold line to the
    position you think gives **90% coverage** on new movies. Then reveal the conformal answer.
    """)
    return


@app.cell
def thresholdwidget_class(anywidget, traitlets):
    class ThresholdWidget(anywidget.AnyWidget):
        _esm = r"""
    function render({ model, el }) {
      const W = 680, H = 210, PAD = 30, Y0 = 160;
      const NS = "http://www.w3.org/2000/svg";
      const svg = document.createElementNS(NS, "svg");
      svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
      Object.assign(svg.style, { width: "100%", maxWidth: W + "px", userSelect: "none", touchAction: "none", cursor: "ew-resize" });
      el.appendChild(svg);
      const mk = (tag, attrs) => { const e = document.createElementNS(NS, tag);
        for (const k in attrs) e.setAttribute(k, attrs[k]); svg.appendChild(e); return e; };
      const toSvg = (evt) => { const p = svg.createSVGPoint(); p.x = evt.clientX; p.y = evt.clientY;
        return p.matrixTransform(svg.getScreenCTM().inverse()); };
      const sx = v => PAD + v * (W - 2 * PAD);
      const inv = px => Math.max(0, Math.min(1, (px - PAD) / (W - 2 * PAD)));
      // deterministic jitter so the dots do not move between redraws
      const jit = i => { const s = Math.sin(i * 12.9898) * 43758.5453; return s - Math.floor(s); };
      let dragging = false;
      function draw() {
        const scores = model.get("scores"), t = model.get("t");
        svg.innerHTML = "";
        mk("line", { x1: sx(0), x2: sx(1), y1: Y0, y2: Y0, stroke: "currentColor", "stroke-opacity": 0.5 });
        for (let k = 0; k <= 10; k++) {
          mk("line", { x1: sx(k / 10), x2: sx(k / 10), y1: Y0, y2: Y0 + 5, stroke: "currentColor", "stroke-opacity": 0.5 });
          const tx = mk("text", { x: sx(k / 10), y: Y0 + 18, "text-anchor": "middle", "font-size": 11, fill: "currentColor" });
          tx.textContent = (k / 10).toFixed(1);
        }
        const lab = mk("text", { x: W / 2, y: Y0 + 36, "text-anchor": "middle", "font-size": 12, fill: "currentColor" });
        lab.textContent = "nonconformity score  s = 1 − p(true class)";
        let below = 0;
        scores.forEach((s, i) => {
          const ok = s <= t; below += ok;
          mk("circle", { cx: sx(s), cy: 25 + jit(i) * (Y0 - 35), r: 3.2, fill: ok ? "#59a14f" : "#e15759", "fill-opacity": 0.75 });
        });
        mk("line", { x1: sx(t), x2: sx(t), y1: 8, y2: Y0, stroke: "#222", "stroke-width": 3, "stroke-dasharray": "6 4" });
        const frac = below / scores.length;
        const tx = mk("text", { x: Math.min(sx(t) + 8, W - 250), y: 18, "font-size": 13, "font-weight": "bold", fill: "currentColor" });
        tx.textContent = `t = ${t.toFixed(3)}: ${(frac * 100).toFixed(1)}% of scores ≤ t`;
      }
      function move(e) { model.set("t", Math.round(inv(toSvg(e).x) * 1000) / 1000); draw(); }
      svg.addEventListener("pointerdown", e => { dragging = true; svg.setPointerCapture(e.pointerId); move(e); });
      svg.addEventListener("pointermove", e => dragging && move(e));
      const stop = () => { if (dragging) { dragging = false; model.save_changes(); } };
      svg.addEventListener("pointerup", stop);
      svg.addEventListener("pointerleave", stop);
      model.on("change:t", draw); model.on("change:scores", draw); draw();
    }
    export default { render };
    """
        scores = traitlets.List(traitlets.Float()).tag(sync=True)
        t = traitlets.Float(0.2).tag(sync=True)

    return (ThresholdWidget,)


@app.cell
def threshold_widget(ThresholdWidget, mo, nonconformity, p_cal, y_cal):
    cal_scores = nonconformity(p_cal, y_cal)
    threshold = mo.ui.anywidget(
        ThresholdWidget(scores=[float(s) for s in cal_scores], t=0.2)
    )
    reveal_q = mo.ui.run_button(label="Reveal the conformal threshold q̂")
    mo.vstack([threshold, reveal_q])
    return cal_scores, reveal_q, threshold


@app.cell
def threshold_reveal(
    cal_scores,
    conformal_qhat,
    mo,
    np,
    p_test,
    prediction_sets,
    reveal_q,
    threshold,
    y_test,
):
    _t = threshold.value["t"]
    _test_cov = lambda q: prediction_sets(p_test, q)[
        np.arange(len(y_test)), y_test
    ].mean()
    _mine = mo.md(
        f"Your threshold **t = {_t:.3f}** covers **{np.mean(cal_scores <= _t):.1%}** of the calibration scores."
    )
    mo.stop(
        not reveal_q.value,
        mo.vstack(
            [_mine, mo.md("_Press the button to compare with the conformal answer._")]
        ),
    )
    _n = len(cal_scores)
    _level = np.ceil((_n + 1) * 0.9) / _n
    q_hat_demo = conformal_qhat(cal_scores, 0.1)
    mo.vstack(
        [
            _mine,
            mo.md(f"""
    **The conformal answer for α = 0.1 and n = {_n}:**

    $$\\text{{level}} = \\frac{{\\lceil ({_n}+1)(1-0.1)\\rceil}}{{{_n}}} = \\frac{{{int(np.ceil((_n + 1) * 0.9))}}}{{{_n}}} = {_level:.4f}
    \\quad\\Rightarrow\\quad \\hat q = {q_hat_demo:.3f}$$

    In probability terms: **a label joins the set if the model gives it at least $1-\\hat q$ = {1 - q_hat_demo:.3f}**.
    (The article's review classifier got 0.37.) The small correction above the plain 0.9 quantile keeps the guarantee valid in finite samples.
    """),
            mo.hstack(
                [
                    mo.stat(f"{_test_cov(_t):.1%}", label="test coverage with YOUR t"),
                    mo.stat(
                        f"{_test_cov(q_hat_demo):.1%}", label="test coverage with q̂"
                    ),
                    mo.stat(
                        f"{prediction_sets(p_test, q_hat_demo).sum(1).mean():.2f}",
                        label="average set size with q̂",
                    ),
                ]
            ),
            mo.md(
                "The score histogram **is** the model's actual error pattern on held-out data. "
                "Conformal prediction calibrates against that pattern, whatever the probabilities claim."
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4 · Prediction sets: one label when sure, several when not

    The background shows the **set size** at every point of feature space for the chosen $\alpha$.
    <span style="color:#59a14f">■ one label</span> ·
    <span style="color:#f28e2b">■ two labels</span> ·
    <span style="color:#e15759">■ three labels</span> ·
    <span style="color:#9e9e9e">■ empty</span>.
    Drag the crosshair to probe one movie.

    **Try this**
    1. Probe the middle, where the classes overlap: the set grows. Probe a cluster centre: one label.
    2. Decrease α to 0.01: almost everything turns orange or red. *Valid, but useless.*
    3. Increase α to 0.4: grey **empty sets** appear. With three classes, the model can be unsure of every label.
    """)
    return


@app.cell
def alpha_ui(mo):
    alpha = mo.ui.slider(
        0.01, 0.5, step=0.01, value=0.1, label="α (error rate)", show_value=True
    )
    alpha
    return (alpha,)


@app.cell
def probewidget_class(anywidget, traitlets):
    class ProbeWidget(anywidget.AnyWidget):
        _esm = r"""
    function render({ model, el }) {
      const W = 540, H = 480, PAD = 26;
      const [XMIN, XMAX, YMIN, YMAX] = model.get("bounds");
      const SETC = ["#9e9e9e", "#59a14f", "#f28e2b", "#e15759"];
      const CLS = ["#4e79a7", "#b07aa1", "#59a1a0"];
      const NS = "http://www.w3.org/2000/svg";
      const svg = document.createElementNS(NS, "svg");
      svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
      Object.assign(svg.style, { width: "100%", maxWidth: W + "px", userSelect: "none", touchAction: "none", cursor: "crosshair" });
      el.appendChild(svg);
      const mk = (tag, attrs) => { const e = document.createElementNS(NS, tag);
        for (const k in attrs) e.setAttribute(k, attrs[k]); svg.appendChild(e); return e; };
      const toSvg = (evt) => { const p = svg.createSVGPoint(); p.x = evt.clientX; p.y = evt.clientY;
        return p.matrixTransform(svg.getScreenCTM().inverse()); };
      const sx = v => PAD + (v - XMIN) / (XMAX - XMIN) * (W - 2 * PAD);
      const sy = v => H - PAD - (v - YMIN) / (YMAX - YMIN) * (H - 2 * PAD);
      const ix = px => Math.max(XMIN, Math.min(XMAX, XMIN + (px - PAD) / (W - 2 * PAD) * (XMAX - XMIN)));
      const iy = py => Math.max(YMIN, Math.min(YMAX, YMIN + (H - PAD - py) / (H - 2 * PAD) * (YMAX - YMIN)));
      let dragging = false;
      function draw() {
        svg.innerHTML = "";
        const G = model.get("G"), grid = model.get("grid");
        const cw = (W - 2 * PAD) / G, ch = (H - 2 * PAD) / G;
        for (let j = 0; j < G; j++) for (let i = 0; i < G; i++)
          mk("rect", { x: PAD + i * cw, y: H - PAD - (j + 1) * ch, width: cw + 0.6, height: ch + 0.6,
                       fill: SETC[grid[j * G + i]], "fill-opacity": 0.32 });
        for (const [x, y, c] of model.get("points"))
          mk("circle", { cx: sx(x), cy: sy(y), r: 2.6, fill: CLS[c], "fill-opacity": 0.85 });
        mk("rect", { x: PAD, y: PAD, width: W - 2 * PAD, height: H - 2 * PAD, fill: "none", stroke: "currentColor", "stroke-opacity": 0.4 });
        const px = sx(model.get("px")), py = sy(model.get("py"));
        mk("line", { x1: px - 16, x2: px + 16, y1: py, y2: py, stroke: "#222", "stroke-width": 2 });
        mk("line", { x1: px, x2: px, y1: py - 16, y2: py + 16, stroke: "#222", "stroke-width": 2 });
        mk("circle", { cx: px, cy: py, r: 9, fill: "none", stroke: "#222", "stroke-width": 2.5 });
      }
      function move(e) { const p = toSvg(e); model.set("px", ix(p.x)); model.set("py", iy(p.y)); draw(); }
      svg.addEventListener("pointerdown", e => { dragging = true; svg.setPointerCapture(e.pointerId); move(e); });
      svg.addEventListener("pointermove", e => dragging && move(e));
      const stop = () => { if (dragging) { dragging = false; model.save_changes(); } };
      svg.addEventListener("pointerup", stop);
      svg.addEventListener("pointerleave", stop);
      model.on("change:grid", draw); model.on("change:px", draw); model.on("change:py", draw); draw();
    }
    export default { render };
    """
        bounds = traitlets.List(traitlets.Float()).tag(sync=True)
        G = traitlets.Int(60).tag(sync=True)
        grid = traitlets.List(traitlets.Int()).tag(sync=True)
        points = traitlets.List(traitlets.List()).tag(sync=True)
        px = traitlets.Float(0.0).tag(sync=True)
        py = traitlets.Float(0.3).tag(sync=True)

    return (ProbeWidget,)


@app.cell
def grid_probs(BOUNDS, X_test, model, np, y_test):
    # Model probabilities on a G x G grid (row j = y, column i = x), computed once
    GRID_N = 60
    _xc = np.linspace(BOUNDS[0], BOUNDS[1], GRID_N + 1)
    _yc = np.linspace(BOUNDS[2], BOUNDS[3], GRID_N + 1)
    _XX, _YY = np.meshgrid((_xc[:-1] + _xc[1:]) / 2, (_yc[:-1] + _yc[1:]) / 2)
    grid_p = model.predict_proba(np.column_stack([_XX.ravel(), _YY.ravel()]))
    probe_points = [
        [float(a), float(b), int(c)] for (a, b), c in zip(X_test[:350], y_test[:350])
    ]
    return GRID_N, grid_p, probe_points


@app.cell
def probe_widget(BOUNDS, GRID_N, ProbeWidget, mo, probe_points):
    probe = mo.ui.anywidget(
        ProbeWidget(bounds=BOUNDS, G=GRID_N, grid=[1] * GRID_N**2, points=probe_points)
    )
    return (probe,)


@app.cell
def alpha_qhat(alpha, cal_scores, conformal_qhat, grid_p, prediction_sets, probe):
    q_hat = conformal_qhat(cal_scores, alpha.value)
    # Push the new set-size map into the widget without re-creating it (keeps the probe position)
    probe.widget.grid = [int(s) for s in prediction_sets(grid_p, q_hat).sum(1)]
    return (q_hat,)


@app.cell
def probe_view(
    CLASS_COLORS, CLASS_NAMES, SET_COLORS, alt, mo, model, np, pd, probe, q_hat
):
    _p = model.predict_proba(np.array([[probe.value["px"], probe.value["py"]]]))[0]
    _in = (1 - _p) <= q_hat
    _df = pd.DataFrame(
        {"label": CLASS_NAMES, "p": _p, "in set": np.where(_in, "in set", "out")}
    )
    _bars = (
        alt.Chart(_df)
        .mark_bar()
        .encode(
            y=alt.Y("label:N", sort=CLASS_NAMES, title=None),
            x=alt.X(
                "p:Q", scale=alt.Scale(domain=[0, 1]), title="predicted probability"
            ),
            color=alt.Color(
                "label:N",
                scale=alt.Scale(domain=CLASS_NAMES, range=CLASS_COLORS),
                legend=None,
            ),
            opacity=alt.Opacity(
                "in set:N",
                scale=alt.Scale(domain=["in set", "out"], range=[1.0, 0.25]),
                legend=None,
            ),
        )
    )
    _rule = (
        alt.Chart(pd.DataFrame({"t": [max(0.0, 1 - q_hat)]}))
        .mark_rule(strokeDash=[6, 4], color="#222", size=2)
        .encode(x="t:Q")
    )
    _chart = (_bars + _rule).properties(
        width=300,
        height=140,
        title=f"labels at or above 1 − q̂ = {max(0.0, 1 - q_hat):.3f} join the set",
    )
    _set = [n for n, k in zip(CLASS_NAMES, _in) if k]
    _c = SET_COLORS[min(len(_set), 3)]
    _chips = (
        " ".join(f"<b>{s}</b>" for s in _set)
        or "<i>∅ (empty set: route to a human)</i>"
    )
    mo.hstack(
        [
            probe,
            mo.vstack(
                [
                    mo.md(
                        f"**Point prediction:** {CLASS_NAMES[_p.argmax()]} ({_p.max():.0%})"
                    ),
                    mo.Html(
                        f'<div style="border-left:6px solid {_c};padding:6px 10px">Conformal set: {{ {_chips} }}</div>'
                    ),
                    _chart,
                ]
            ),
        ],
        widths=[1.1, 1],
        align="center",
    )
    return


@app.cell
def tradeoff_view(
    alpha,
    alt,
    cal_scores,
    conformal_qhat,
    mo,
    np,
    p_test,
    pd,
    prediction_sets,
    q_hat,
    y_test,
):
    _sets = prediction_sets(p_test, q_hat)
    _size = _sets.sum(1)
    _cov = _sets[np.arange(len(y_test)), y_test].mean()

    # Sweep alpha to show the coverage / set-size trade-off
    _rows = []
    for _a in np.round(np.arange(0.01, 0.51, 0.01), 2):
        _s = prediction_sets(p_test, conformal_qhat(cal_scores, _a))
        _rows.append(
            {
                "alpha": _a,
                "coverage": _s[np.arange(len(y_test)), y_test].mean(),
                "avg set size": _s.sum(1).mean(),
            }
        )
    _sweep = pd.DataFrame(_rows)
    _base = alt.Chart(_sweep).encode(x=alt.X("alpha:Q", title="α"))
    _now = (
        alt.Chart(pd.DataFrame({"alpha": [alpha.value]}))
        .mark_rule(color="#222", strokeDash=[6, 4])
        .encode(x="alpha:Q")
    )
    _cov_chart = (
        _base.mark_line(color="#59a14f", strokeWidth=3).encode(
            y=alt.Y("coverage:Q", scale=alt.Scale(domain=[0.4, 1]))
        )
        + alt.Chart(_sweep)
        .mark_line(color="#222", strokeDash=[2, 2])
        .encode(x="alpha:Q", y=alt.Y("t:Q"))
        .transform_calculate(t="1 - datum.alpha")
        + _now
    ).properties(width=300, height=200, title="test coverage vs target 1 − α")
    _size_chart = (
        _base.mark_line(color="#f28e2b", strokeWidth=3).encode(y="avg set size:Q")
        + _now
    ).properties(width=300, height=200, title="average set size")
    mo.vstack(
        [
            mo.hstack(
                [
                    mo.stat(
                        f"{_cov:.1%}",
                        label=f"test coverage (target {1 - alpha.value:.0%})",
                    ),
                    mo.stat(f"{_size.mean():.2f}", label="average set size"),
                    mo.stat(f"{(_size == 1).mean():.1%}", label="single-label sets"),
                    mo.stat(f"{(_size >= 2).mean():.1%}", label="ambiguous sets"),
                    mo.stat(f"{(_size == 0).mean():.1%}", label="empty sets"),
                ]
            ),
            alt.hconcat(_cov_chart, _size_chart),
            mo.md(
                "**Coverage only means something next to set size.** The article's review classifier hit 91.8% coverage, "
                "but returned {Fresh, Rotten} for 53.4% of reviews: the honest price of a 69%-accuracy model."
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5 · The guarantee: marginal, and random

    For any model, data set and number of classes, if calibration and test data are **exchangeable**:

    $$1-\alpha \;\le\; P\big(Y_{\text{new}} \in C(X_{\text{new}})\big) \;\le\; 1-\alpha+\frac{1}{n+1}.$$

    The probability is over **both** the calibration set and the new point. A single calibration draw can land
    slightly below $1-\alpha$, as easily as above it (the article's 91.8% was one draw). Below, each experiment
    reshuffles the held-out pool into a new calibration set and a new test set.

    **Try this**
    1. Set $n_{cal} = 20$. The coverages scatter widely, and many experiments miss the target.
    2. Set $n_{cal} = 500$ (the article's choice, "a reasonable floor"). The spread is narrow.
    3. Set $n_{cal} = 5$ with $\alpha = 0.1$: $\lceil 6 \cdot 0.9\rceil/5 > 1$, so $\hat q=\infty$ and every set holds all labels.
    """)
    return


@app.cell
def sim_ui(mo):
    n_cal = mo.ui.dropdown(
        {str(v): v for v in [5, 10, 20, 50, 100, 200, 500, 1000]},
        value="20",
        label="calibration size n_cal",
    )
    alpha_sim = mo.ui.slider(
        0.05, 0.3, step=0.05, value=0.1, label="α", show_value=True
    )
    reroll = mo.ui.button(
        value=0, on_click=lambda v: v + 1, label="🎲 Run 400 new experiments"
    )
    mo.hstack([n_cal, alpha_sim, reroll], justify="start")
    return alpha_sim, n_cal, reroll


@app.cell
def sim_view(
    alpha_sim,
    alt,
    conformal_qhat,
    mo,
    n_cal,
    nonconformity,
    np,
    p_pool,
    pd,
    reroll,
    y_pool,
):
    _pool_scores = nonconformity(p_pool, y_pool)
    _rng = np.random.default_rng(1000 + reroll.value)
    _n, _a = n_cal.value, alpha_sim.value
    _covs = []
    for _ in range(400):
        _perm = _rng.permutation(len(_pool_scores))
        _q = conformal_qhat(_pool_scores[_perm[:_n]], _a)
        _covs.append(np.mean(_pool_scores[_perm[_n : _n + 2000]] <= _q))
    _covs = np.array(_covs)
    _df = pd.DataFrame({"coverage": _covs})
    _hist = (
        alt.Chart(_df)
        .mark_bar(color="#59a14f", opacity=0.75)
        .encode(
            x=alt.X(
                "coverage:Q",
                bin=alt.Bin(extent=[0.5, 1.0], step=0.01),
                title="test coverage of one experiment",
            ),
            y=alt.Y("count():Q", title="experiments"),
        )
    )
    _lines = pd.DataFrame(
        {
            "x": [1 - _a, _covs.mean()],
            "what": ["target 1 − α", "average over experiments"],
        }
    )
    _rules = (
        alt.Chart(_lines)
        .mark_rule(size=2.5)
        .encode(
            x="x:Q",
            color=alt.Color(
                "what:N", scale=alt.Scale(range=["#222", "#e15759"]), title=None
            ),
            strokeDash=alt.StrokeDash("what:N", legend=None),
        )
    )
    mo.vstack(
        [
            mo.hstack(
                [
                    mo.stat(f"{_covs.mean():.1%}", label="average coverage"),
                    mo.stat(
                        f"[{1 - _a:.1%}, {1 - _a + 1 / (_n + 1):.1%}]",
                        label="theoretical band for the average",
                    ),
                    mo.stat(
                        f"{(_covs < 1 - _a).mean():.0%}",
                        label="single experiments below target",
                    ),
                    mo.stat(f"{_covs.std():.3f}", label="spread (sd)"),
                ]
            ),
            (_hist + _rules).properties(width="container", height=240),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 6 · Common mistakes and edge cases

    ### 6a · Treating the guarantee as per-input instead of marginal
    The 90% is an **average over the whole test distribution**. In our toy data, *Certified-Fresh* is more spread out,
    so it is harder. Standard conformal can over-cover the easy classes and under-cover the hard one, and still hit 90% on average.
    **Class-conditional (Mondrian)** conformal computes one $\hat q_k$ per class, from the calibration points of that class only.
    """)
    return


@app.cell
def mondrian_ui(mo):
    alpha_m = mo.ui.slider(0.05, 0.3, step=0.05, value=0.1, label="α", show_value=True)
    alpha_m
    return (alpha_m,)


@app.cell
def mondrian_view(
    CLASS_NAMES,
    alpha_m,
    alt,
    cal_scores,
    conformal_qhat,
    mo,
    np,
    p_test,
    pd,
    prediction_sets,
    y_cal,
    y_test,
):
    _std = prediction_sets(p_test, conformal_qhat(cal_scores, alpha_m.value))
    _qk = np.array(
        [conformal_qhat(cal_scores[y_cal == k], alpha_m.value) for k in range(3)]
    )
    _mon = (1 - p_test) <= _qk[None, :]
    _rows = []
    for _name, _s in [("standard (one q̂)", _std), ("Mondrian (q̂ per class)", _mon)]:
        _hit = _s[np.arange(len(y_test)), y_test]
        for _k in range(3):
            _rows.append(
                {
                    "method": _name,
                    "true class": CLASS_NAMES[_k],
                    "coverage": _hit[y_test == _k].mean(),
                }
            )
        _rows.append(
            {"method": _name, "true class": "ALL (marginal)", "coverage": _hit.mean()}
        )
    _df = pd.DataFrame(_rows)
    _order = CLASS_NAMES + ["ALL (marginal)"]
    _bars = (
        alt.Chart(_df)
        .mark_bar()
        .encode(
            x=alt.X(
                "true class:N", sort=_order, title=None, axis=alt.Axis(labelAngle=0)
            ),
            y=alt.Y("coverage:Q", scale=alt.Scale(domain=[0.5, 1])),
            color=alt.Color(
                "true class:N",
                sort=_order,
                scale=alt.Scale(
                    domain=_order, range=["#4e79a7", "#b07aa1", "#59a1a0", "#888"]
                ),
                legend=None,
            ),
            tooltip=[
                "method:N",
                "true class:N",
                alt.Tooltip("coverage:Q", format=".1%"),
            ],
        )
    )
    _rule = (
        alt.Chart(pd.DataFrame({"y": [1 - alpha_m.value]}))
        .mark_rule(color="#222", strokeDash=[6, 4], size=2)
        .encode(y="y:Q")
    )
    _chart = alt.hconcat(
        *[
            alt.layer(_bars.transform_filter(alt.datum.method == _m), _rule).properties(
                width=280, height=220, title=_m
            )
            for _m in _df["method"].unique()
        ]
    )
    mo.vstack(
        [
            _chart,
            mo.md(
                f"Average set size: standard **{_std.sum(1).mean():.2f}**, Mondrian **{_mon.sum(1).mean():.2f}**. "
                "Per-group guarantees cost a little more set size and need enough calibration points *per class*."
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 6b · Letting the calibration data drift from production data
    Exchangeability is **the one assumption** the guarantee rests on. Here, $\hat q$ stays calibrated on the original
    500 movies, but the "production" movies change: their features shift sideways or become noisier.

    **Try this:** add extra noise of 0.8. The model is now wrong more often than the calibration set predicted, and the coverage falls below target.
    """)
    return


@app.cell
def shift_ui(mo):
    shift = mo.ui.slider(
        -3.0, 3.0, step=0.25, value=0.0, label="feature shift", show_value=True
    )
    noise = mo.ui.slider(
        0.0, 1.5, step=0.1, value=0.0, label="extra noise", show_value=True
    )
    mo.hstack([shift, noise], justify="start")
    return noise, shift


@app.cell
def shift_view(
    alt,
    cal_scores,
    conformal_qhat,
    mo,
    model,
    noise,
    np,
    pd,
    prediction_sets,
    sample_movies,
    shift,
):
    _q = conformal_qhat(cal_scores, 0.1)

    def _coverage(s, nz):
        _X, _y = sample_movies(3000, np.random.default_rng(11), shift=s, extra_noise=nz)
        _sets = prediction_sets(model.predict_proba(_X), _q)
        return _sets[np.arange(len(_y)), _y].mean(), _sets.sum(1).mean()

    _cov, _size = _coverage(shift.value, noise.value)
    _curve = pd.DataFrame(
        [
            {"shift": s, "coverage": _coverage(s, noise.value)[0]}
            for s in np.arange(-3, 3.01, 0.25)
        ]
    )
    _chart = (
        alt.Chart(_curve)
        .mark_line(color="#59a14f", strokeWidth=3, point=True)
        .encode(
            x=alt.X("shift:Q", title="feature shift of production data"),
            y=alt.Y("coverage:Q", scale=alt.Scale(domain=[0.3, 1])),
        )
        + alt.Chart(pd.DataFrame({"y": [0.9]}))
        .mark_rule(color="#222", strokeDash=[6, 4])
        .encode(y="y:Q")
        + alt.Chart(pd.DataFrame({"shift": [shift.value], "coverage": [_cov]}))
        .mark_point(size=250, color="#e15759", filled=True)
        .encode(x="shift:Q", y="coverage:Q")
    ).properties(
        width="container",
        height=220,
        title=f"coverage on drifted data (extra noise = {noise.value})",
    )
    mo.vstack(
        [
            mo.hstack(
                [
                    mo.stat(
                        f"{_cov:.1%}", label="coverage on drifted data (target 90%)"
                    ),
                    mo.stat(f"{_size:.2f}", label="average set size"),
                ]
            ),
            _chart,
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 6c · More traps from the article
    - **Too small a calibration set:** a noisy quantile and missed coverage (section 5).
    - **Chasing coverage without checking set size:** {Fresh, Rotten} for every review is valid and useless (section 4).
    - **Not planning for an empty set:** with two classes and a threshold below 0.5 an empty set cannot occur, because one class
      always has $p \ge 0.5$. With more classes or a large α it can (section 4, α = 0.4). Decide in advance: route to a human,
      fall back to a simpler rule, or flag the input for more labelled data.

    ## 7 · From review sets to a movie verdict

    The project calls a movie **Fresh** if at least **60%** of its reviews are positive. Every review now has a set:
    {Fresh}, {Rotten}, or the ambiguous {Fresh, Rotten}. That gives a **range** for the Fresh share:

    - lower end = share of **Fresh-only** sets (best case for Rotten),
    - upper end = share of sets that **include** Fresh (best case for Fresh).

    Verdict: **Fresh** if the lower end ≥ 60%, **Rotten** if the upper end < 60%, otherwise **Uncertain**.
    "Uncertain" does not mean that the model failed. It means that the range crosses the cutoff.

    **Try this:** *The Duchess* had 60.74% positive reviews in the plain pipeline, just above the cutoff.
    Set Fresh-only to 40% and ambiguous to 45% (close to the article's 53.4% ambiguous rate) and see that the verdict cannot be certified.
    """)
    return


@app.cell
def movie_ui(mo):
    fresh_only = mo.ui.slider(
        0, 100, step=1, value=40, label="% reviews with set {Fresh}", show_value=True
    )
    ambiguous = mo.ui.slider(
        0,
        100,
        step=1,
        value=45,
        label="% reviews with set {Fresh, Rotten}",
        show_value=True,
    )
    mo.vstack([fresh_only, ambiguous])
    return ambiguous, fresh_only


@app.cell
def movie_view(alt, ambiguous, fresh_only, mo, pd):
    _fo = fresh_only.value
    _amb = min(ambiguous.value, 100 - _fo)
    _ro = 100 - _fo - _amb
    _lo, _hi = _fo, _fo + _amb
    _verdict, _col = (
        ("Fresh", "#59a14f")
        if _lo >= 60
        else (("Rotten", "#e15759") if _hi < 60 else ("Uncertain", "#f28e2b"))
    )
    _df = pd.DataFrame(
        {
            "set": ["{Fresh}", "{Fresh, Rotten}", "{Rotten}"],
            "share": [_fo, _amb, _ro],
            "order": [0, 1, 2],
        }
    )
    _bar = (
        alt.Chart(_df)
        .mark_bar(height=40)
        .encode(
            x=alt.X(
                "share:Q",
                stack="zero",
                scale=alt.Scale(domain=[0, 100]),
                title="% of the movie's reviews",
            ),
            color=alt.Color(
                "set:N",
                scale=alt.Scale(
                    domain=["{Fresh}", "{Fresh, Rotten}", "{Rotten}"],
                    range=["#b07aa1", "#f28e2b", "#4e79a7"],
                ),
            ),
            order="order:Q",
            tooltip=["set:N", "share:Q"],
        )
    )
    _cut = (
        alt.Chart(pd.DataFrame({"x": [60]}))
        .mark_rule(color="#222", strokeDash=[6, 4], size=3)
        .encode(x="x:Q")
    )
    mo.vstack(
        [
            (_bar + _cut).properties(
                width="container", height=80, title="dashed line = 60% Fresh cutoff"
            ),
            mo.Html(
                f'<div style="font-size:1.2em;border-left:8px solid {_col};padding:6px 12px">'
                f"Fresh share is somewhere in <b>[{_lo}%, {_hi}%]</b> → verdict: <b>{_verdict}</b></div>"
            ),
            mo.md(
                "_A heuristic: the review-level guarantee is marginal, and reviews of the same movie may be dependent, "
                "so it does not become a 90% guarantee for the movie verdict._"
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 8 · Check yourself
    """)
    return


@app.cell
def quiz_ui(mo):
    QUIZ = {
        "q1": (
            "With α = 0.1, what does conformal prediction guarantee?",
            [
                "Each individual prediction set is right with probability 0.9",
                "Averaged over new data (and calibration draws), sets contain the true label at least 90% of the time",
                "The model's predicted probabilities become calibrated",
            ],
            1,
        ),
        "q2": (
            "Which assumption must hold for the guarantee?",
            [
                "The model is calibrated",
                "Calibration and new data are exchangeable",
                "The data are Gaussian",
            ],
            1,
        ),
        "q3": (
            "You lower α from 0.1 to 0.01. What happens?",
            [
                "Coverage rises and sets get bigger",
                "Coverage rises and sets get smaller",
                "Nothing changes",
            ],
            0,
        ),
        "q4": (
            "Binary classifier, threshold 1 − q̂ = 0.37. Can an empty set occur?",
            [
                "Yes, often",
                "No: one class always has p ≥ 0.5 ≥ 0.37",
                "Only for Rotten reviews",
            ],
            1,
        ),
        "q5": (
            "Why use ⌈(n+1)(1−α)⌉/n instead of the plain 1−α quantile?",
            [
                "To make sets smaller",
                "To keep the guarantee valid with a finite calibration set",
                "It is only a rounding convention",
            ],
            1,
        ),
    }
    answers = mo.ui.dictionary(
        {
            k: mo.ui.radio(options=opts, label=f"**{q}**")
            for k, (q, opts, _) in QUIZ.items()
        }
    )
    show_answers = mo.ui.switch(label="Show answers")
    mo.vstack([answers, show_answers])
    return QUIZ, answers, show_answers


@app.cell
def quiz_score(QUIZ, answers, mo, show_answers):
    _score = sum(answers.value[k] == opts[c] for k, (_, opts, c) in QUIZ.items())
    _out = [mo.md(f"### Score: {_score} / {len(QUIZ)}")]
    if show_answers.value:
        _out.append(
            mo.md(
                "\n".join(
                    f"- {'✅' if answers.value[k] == opts[c] else '❌'} **{q}** → {opts[c]}"
                    for k, (q, opts, c) in QUIZ.items()
                )
            )
        )
    mo.vstack(_out)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Recap

    | idea | one line | where you touched it |
    |---|---|---|
    | single answers hide doubt | 51% and 99% look the same after `argmax` | §1 guess-the-wrong-ones |
    | probabilities ≠ probabilities | softmax / vote fractions are not calibrated by default | §2 temperature slider |
    | nonconformity score | $s = 1 - \hat p(y_{\text{true}}\mid x)$ on a held-out calibration set | §3 score strip |
    | conformal threshold | $\hat q$ = quantile at $\lceil (n+1)(1-\alpha)\rceil/n$; include labels with $\hat p \ge 1-\hat q$ | §3 drag-and-reveal |
    | prediction sets | one label when sure, several when ambiguous, sometimes none | §4 probe map |
    | coverage vs size | lower α → more coverage → bigger sets | §4 trade-off curves |
    | marginal guarantee | holds on average, for any model, under exchangeability | §5 experiments, §6a Mondrian |
    | drift breaks it | calibration must look like production | §6b shift sliders |
    | aggregate carefully | review sets → a Fresh-share range → Fresh / Rotten / Uncertain | §7 movie verdict |

    **References:** Vovk, Gammerman & Shafer (2005) *Algorithmic Learning in a Random World* ·
    Sadinle, Lei & Wasserman (2019) *Least Ambiguous Set-Valued Classifiers With Bounded Error Levels* ·
    Guo et al. (2017) *On Calibration of Modern Neural Networks* ·
    Niculescu-Mizil & Caruana (2005) *Predicting Good Probabilities With Supervised Learning*.
    """)
    return


if __name__ == "__main__":
    app.run()
