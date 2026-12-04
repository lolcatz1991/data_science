# /// script
# dependencies = [
#     "altair",
#     "anywidget",
#     "marimo",
#     "numpy",
#     "pandas",
#     "scikit-learn",
#     "traitlets",
# ]
# requires-python = ">=3.12"
# ///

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
    from sklearn.tree import DecisionTreeRegressor

    return DecisionTreeRegressor, alt, anywidget, mo, np, pd, traitlets


@app.cell(hide_code=True)
def title(mo):
    mo.vstack(
        [
            mo.md("# Gradient Boost, one small step at a time: an explorable lesson"),
            mo.Html(
                '<iframe width="560" height="315" src="https://www.youtube.com/embed/videoseries?list=PLblh5JKOoLUJjeXUvUE0maghNuY2_5fY6" title="StatQuest Gradient Boost playlist" frameborder="0" allowfullscreen></iframe>'
            ),
            mo.md("""Based on the **StatQuest Gradient Boost playlist** by Josh Starmer: *Part 1 Regression Main Ideas*, *Part 2 Regression Details*, *Part 3 Classification* and *Part 4 Classification Details*.

    Gradient boost starts with **one leaf** (a plain guess), then adds trees that each fit the **errors the model still makes**.
    Every tree is scaled by the same small **learning rate**, so the model walks toward the data in many small steps.
    The companion notebook `xgboost_explained.py` (same folder) shows how XGBoost changes these trees.

    **Color language used throughout:** <span style="color:#6c5b7b">**purple = observed data**</span> ·
    <span style="color:#e4572e">**red = current prediction**</span> ·
    <span style="color:#999">**gray = previous prediction**</span> ·
    <span style="color:#2E86AB">**blue = negative residual**</span> ·
    <span style="color:#F18F01">**orange = positive residual**</span>"""),
        ]
    )
    return


@app.cell
def core(DecisionTreeRegressor, np):
    COLORS = {
        "data": "#6c5b7b",
        "pred": "#e4572e",
        "ghost": "#999999",
        "neg": "#2E86AB",
        "pos": "#F18F01",
    }

    def sigmoid(z):
        return 1 / (1 + np.exp(-z))

    def gb_regress(X, y, M, nu, leaves, loss="squared"):
        """Gradient boost for regression, step by step as in Part 2. Returns every intermediate state."""
        X, y = np.asarray(X, float), np.asarray(y, float)
        F = np.full(
            len(y), np.mean(y) if loss == "squared" else np.median(y)
        )  # Step 1: argmin of the loss
        states = [{"F": F.copy(), "r": None, "leaf": None, "gamma": None}]
        for _ in range(M):
            _res = y - F
            r = (
                _res if loss == "squared" else np.sign(_res)
            )  # (A) pseudo-residuals = -dL/dF
            _tree = DecisionTreeRegressor(max_leaf_nodes=leaves, random_state=0).fit(
                X, r
            )  # (B)
            leaf = _tree.apply(X)
            _agg = np.mean if loss == "squared" else np.median  # (C) argmin per leaf
            gamma = {int(l): float(_agg(_res[leaf == l])) for l in np.unique(leaf)}
            F = F + nu * np.array([gamma[int(l)] for l in leaf])  # (D) small step
            states.append(
                {"F": F.copy(), "r": r, "leaf": leaf, "gamma": gamma, "tree": _tree}
            )
        return states

    def gb_classify(X, y, M, nu, leaves, leaf_rule="newton"):
        """Gradient boost for classification on the log(odds) scale (Parts 3-4)."""
        X, y = np.asarray(X, float), np.asarray(y, float)
        F = np.full(
            len(y), np.log(y.mean() / (1 - y.mean()))
        )  # Step 1: log(odds) of the data
        states = [{"F": F.copy(), "r": None, "leaf": None, "gamma": None}]
        for _ in range(M):
            p = sigmoid(F)
            r = y - p  # (A) residuals on the probability scale
            _tree = DecisionTreeRegressor(max_leaf_nodes=leaves, random_state=0).fit(
                X, r
            )
            leaf = _tree.apply(X)
            gamma = {}
            for l in np.unique(leaf):
                _m = leaf == l
                gamma[int(l)] = float(
                    r[_m].sum() / (p[_m] * (1 - p[_m])).sum()
                    if leaf_rule == "newton"
                    else r[_m].mean()
                )  # (C) Σ residual / Σ p(1-p)
            F = F + nu * np.array([gamma[int(l)] for l in leaf])
            states.append(
                {"F": F.copy(), "r": r, "leaf": leaf, "gamma": gamma, "tree": _tree}
            )
        return states

    return COLORS, gb_classify, gb_regress, sigmoid


@app.cell
def stepper_class(anywidget, traitlets):
    class BoostStepper(anywidget.AnyWidget):
        """Step through the trees. Each row is one person: purple = observed, red = prediction, gray = previous."""

        _esm = r"""
    function render({ model, el }) {
      const W = 680, ROW = 34, PADL = 120, PADR = 30, TOP = 26;
      const NS = "http://www.w3.org/2000/svg";
      const ctl = document.createElement("div"); el.appendChild(ctl);
      const svg = document.createElementNS(NS, "svg"); el.appendChild(svg);
      Object.assign(svg.style, { width: "100%", maxWidth: W + "px", userSelect: "none" });
      const cap = document.createElement("div"); cap.style.font = "14px sans-serif"; cap.style.marginTop = "4px"; el.appendChild(cap);
      const mk = (tag, attrs) => { const e = document.createElementNS(NS, tag); for (const k in attrs) e.setAttribute(k, attrs[k]); svg.appendChild(e); return e; };
      let timer = null;
      const go = d => { const n = model.get("states").length; model.set("i", Math.max(0, Math.min(n - 1, model.get("i") + d))); model.save_changes(); };
      for (const [t, d] of [["⏮", -1e9], ["◀ tree", -1], ["tree ▶", 1], ["⏭", 1e9]]) {
        const b = document.createElement("button"); b.textContent = t; b.style.marginRight = "4px"; b.onclick = () => go(d); ctl.appendChild(b); }
      const play = document.createElement("button"); play.textContent = "▶ play"; ctl.appendChild(play);
      play.onclick = () => { if (timer) { clearInterval(timer); timer = null; play.textContent = "▶ play"; return; }
        if (model.get("i") >= model.get("states").length - 1) { model.set("i", 0); model.save_changes(); }
        play.textContent = "⏸ pause";
        timer = setInterval(() => { if (model.get("i") >= model.get("states").length - 1) { clearInterval(timer); timer = null; play.textContent = "▶ play"; return; } go(1); }, 450); };
      function draw() {
        const S = model.get("states"), i = model.get("i"), s = S[i], prev = S[Math.max(0, i - 1)];
        const obs = model.get("obs"), names = model.get("names"), lo = model.get("xmin"), hi = model.get("xmax");
        const sx = v => PADL + (Math.max(lo, Math.min(hi, v)) - lo) / (hi - lo) * (W - PADL - PADR);
        const H = TOP + names.length * ROW + 24;
        svg.setAttribute("viewBox", `0 0 ${W} ${H}`); svg.innerHTML = "";
        for (let k = 0; k <= 4; k++) { const v = lo + k * (hi - lo) / 4;
          mk("line", { x1: sx(v), x2: sx(v), y1: TOP - 6, y2: H - 20, stroke: "rgba(128,128,128,0.2)" });
          mk("text", { x: sx(v), y: H - 6, "text-anchor": "middle", "font-size": 11, fill: "currentColor" }).textContent = +v.toFixed(2); }
        mk("text", { x: PADL, y: 14, "font-size": 12, fill: "currentColor" }).textContent = model.get("unit");
        names.forEach((nm, j) => {
          const y = TOP + j * ROW + ROW / 2, o = obs[j], p = s.pred[j], q = prev.pred[j];
          mk("text", { x: PADL - 10, y: y + 4, "text-anchor": "end", "font-size": 12, fill: "currentColor" }).textContent = nm;
          mk("line", { x1: sx(p), x2: sx(o), y1: y, y2: y, stroke: o - p < 0 ? "#2E86AB" : "#F18F01", "stroke-width": 4, opacity: 0.6 });
          if (i > 0) mk("circle", { cx: sx(q), cy: y, r: 6, fill: "#999", opacity: 0.6 });
          mk("circle", { cx: sx(o), cy: y, r: 8, fill: "#6c5b7b" });
          mk("rect", { x: sx(p) - 3, y: y - 11, width: 6, height: 22, fill: "#e4572e", rx: 2 });
          mk("text", { x: W - 4, y: y + 4, "text-anchor": "end", "font-size": 11, fill: o - p < 0 ? "#2E86AB" : "#F18F01" }).textContent = (o - p >= 0 ? "+" : "") + (o - p).toFixed(2);
        });
        cap.innerHTML = `<b>after ${i} tree${i === 1 ? "" : "s"}</b> · ${s.caption}`;
      }
      model.on("change:i", draw); model.on("change:states", draw); draw();
      return () => clearInterval(timer);
    }
    export default { render };
    """
        states = traitlets.List(traitlets.Dict()).tag(sync=True)
        obs = traitlets.List(traitlets.Float()).tag(sync=True)
        names = traitlets.List(traitlets.Unicode()).tag(sync=True)
        i = traitlets.Int(0).tag(sync=True)
        xmin = traitlets.Float(0.0).tag(sync=True)
        xmax = traitlets.Float(1.0).tag(sync=True)
        unit = traitlets.Unicode("").tag(sync=True)

    return (BoostStepper,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. Regression: start with a leaf, then fit the residuals (Part 1)

    The video predicts **weight** from height, favorite color and gender. Edit the weights in the table if you like.

    1. The first "tree" is a single leaf: the **average weight**, 71.2 kg.
    2. The errors of that guess are the **(pseudo-)residuals**: observed − predicted. For the first person 88 − 71.2 = 16.8.
    3. A regression tree (here with at most **4 leaves**; 8–32 is typical) is fitted to the **residuals**, not to the weights. A leaf with several residuals outputs their **mean**.
    4. Without a learning rate, 71.2 + 16.8 = 88: a perfect fit, i.e. low bias but **high variance**. So every tree is scaled by the **learning rate ν**: 71.2 + 0.1 × 16.8 = **72.9**.
    5. Repeat with the new, smaller residuals.
    """)
    return


@app.cell
def weights_table(mo, pd):
    weights_table = mo.ui.data_editor(
        pd.DataFrame(
            {
                "name": ["P1", "P2", "P3", "P4", "P5", "P6"],
                "height": [1.6, 1.6, 1.5, 1.8, 1.5, 1.4],
                "color": ["Blue", "Green", "Blue", "Red", "Green", "Blue"],
                "gender": ["M", "F", "F", "M", "M", "F"],
                "weight": [88.0, 76.0, 56.0, 73.0, 77.0, 57.0],
            }
        )
    )
    reg_nu = mo.ui.slider(
        steps=[0.05, 0.1, 0.2, 0.3, 0.5, 1.0],
        value=0.1,
        label="learning rate ν",
        show_value=True,
    )
    reg_leaves = mo.ui.slider(
        2, 6, step=1, value=4, label="max leaves per tree", show_value=True
    )
    mo.vstack([weights_table, mo.hstack([reg_nu, reg_leaves], justify="start")])
    return reg_leaves, reg_nu, weights_table


@app.cell
def reg_states(gb_regress, np, pd, reg_leaves, reg_nu, weights_table):
    reg_df = pd.DataFrame(weights_table.value)
    reg_X = np.c_[
        reg_df["height"].astype(float),
        (reg_df["gender"] == "F").astype(float),
        *[(reg_df["color"] == c).astype(float) for c in ["Blue", "Green", "Red"]],
    ]
    reg_y = reg_df["weight"].astype(float).to_numpy()
    reg_run = gb_regress(reg_X, reg_y, 50, reg_nu.value, reg_leaves.value)
    return reg_df, reg_run, reg_y


@app.cell
def reg_stepper(BoostStepper, mo, np, reg_df, reg_run, reg_y):
    def _caption(k, s):
        if k == 0:
            return f"single leaf = average weight <b>{s['F'][0]:.1f}</b>"
        _sse = float(((reg_y - s["F"]) ** 2).sum())
        return f"leaf outputs {', '.join(f'{v:+.1f}' for v in s['gamma'].values())} · Σ residual² = <b>{_sse:.1f}</b>"

    _lo, _hi = (
        float(np.floor(reg_y.min() / 5) * 5 - 5),
        float(np.ceil(reg_y.max() / 5) * 5 + 5),
    )
    reg_stepper = mo.ui.anywidget(
        BoostStepper(
            states=[
                {"pred": s["F"].round(3).tolist(), "caption": _caption(k, s)}
                for k, s in enumerate(reg_run)
            ],
            obs=reg_y.tolist(),
            names=[
                f"{n} ({g}, {c})"
                for n, g, c in zip(reg_df["name"], reg_df["gender"], reg_df["color"])
            ],
            xmin=_lo,
            xmax=_hi,
            unit="weight (kg)",
        )
    )
    reg_stepper
    return (reg_stepper,)


@app.cell
def reg_tree_view(mo, np, pd, reg_df, reg_run, reg_stepper):
    _i = reg_stepper.value["i"]
    if _i == 0:
        _out = mo.md("Step to tree 1 to see which people share a leaf.")
    else:
        _s, _prev = reg_run[_i], reg_run[_i - 1]
        _out = mo.ui.table(
            pd.DataFrame(
                {
                    "person": reg_df["name"],
                    "previous prediction": _prev["F"].round(2),
                    "residual (tree input)": _s["r"].round(2),
                    "leaf": [
                        f"leaf {list(_s['gamma']).index(int(l)) + 1}"
                        for l in _s["leaf"]
                    ],
                    "leaf output": [round(_s["gamma"][int(l)], 2) for l in _s["leaf"]],
                    "new prediction": _s["F"].round(2),
                }
            ),
            selection=None,
        )
    mo.vstack([mo.md(f"**Tree {_i} in detail**"), _out])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.callout(
        mo.md("""
    **Try this**

    1. Step to tree 1. P1's leaf output is **16.8** and the new prediction is **72.9**; the leaves group {P3, P6}, {P2}, {P4, P5}, {P1}, like the video. Tree 2 moves P1 to **74.4**.
    2. Press **play**: the red bars creep toward the purple dots and every residual shrinks.
    3. Set **ν = 1**: one tree is enough to hit every training point exactly. That is the overfitting the learning rate prevents.
    """),
        kind="info",
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Many small steps generalize better

    The video quotes Jerome Friedman: taking lots of small steps in the right direction gives better predictions on **new data**.
    Here is that claim on real data: `scikit-learn`'s **diabetes** data (442 patients, disease progression after one year), split into train and test.
    """)
    return


@app.cell
def lr_chart(COLORS, alt, mo, np, pd):
    from sklearn.datasets import load_diabetes
    from sklearn.ensemble import GradientBoostingRegressor
    from sklearn.model_selection import train_test_split

    _X, _y = load_diabetes(return_X_y=True)
    _Xtr, _Xte, _ytr, _yte = train_test_split(_X, _y, random_state=0)
    _rows = []
    for _nu in (1.0, 0.3, 0.1, 0.03):
        _m = GradientBoostingRegressor(
            learning_rate=_nu, n_estimators=400, max_leaf_nodes=8, random_state=0
        ).fit(_Xtr, _ytr)
        for _k, (_ptr, _pte) in enumerate(
            zip(_m.staged_predict(_Xtr), _m.staged_predict(_Xte)), start=1
        ):
            if _k % 4 == 0 or _k == 1:
                _rows.append(
                    {
                        "trees": _k,
                        "ν": f"ν = {_nu:g}",
                        "set": "train",
                        "RMSE": float(np.sqrt(np.mean((_ytr - _ptr) ** 2))),
                    }
                )
                _rows.append(
                    {
                        "trees": _k,
                        "ν": f"ν = {_nu:g}",
                        "set": "test",
                        "RMSE": float(np.sqrt(np.mean((_yte - _pte) ** 2))),
                    }
                )
    _df = pd.DataFrame(_rows)
    _best = _df[_df["set"] == "test"].groupby("ν")["RMSE"].min().round(1)
    _chart = (
        alt.Chart(_df)
        .mark_line()
        .encode(
            x="trees:Q",
            y=alt.Y("RMSE:Q", scale=alt.Scale(zero=False)),
            color=alt.Color("ν:N", scale=alt.Scale(scheme="plasma")),
            strokeDash=alt.StrokeDash(
                "set:N",
                scale=alt.Scale(domain=["test", "train"], range=[[1, 0], [4, 4]]),
            ),
        )
        .properties(
            width="container",
            height=280,
            title="Diabetes data: solid = test error, dashed = training error",
        )
    )
    mo.vstack(
        [
            _chart,
            mo.md(
                "Best test RMSE per learning rate: "
                + " · ".join(f"{k}: **{v}**" for k, v in _best.items())
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. The algorithm in full (Part 2)

    **Input:** data $\{(x_i, y_i)\}_{i=1}^n$ and a differentiable **loss function**. For regression the video uses $L = \tfrac12(\text{observed} - \text{predicted})^2$, whose derivative is
    $-(\text{observed} - \text{predicted})$: the negative residual. (The ½ only makes the 2 cancel.)

    **Step 1.** Start with a constant: $F_0(x) = \underset{\gamma}{\operatorname{argmin}} \sum_i L(y_i, \gamma)$.

    **Step 2.** For $m = 1$ to $M$ (usually 100):

    - (A) **pseudo-residuals** $r_{im} = -\left[\frac{\partial L(y_i, F(x_i))}{\partial F(x_i)}\right]_{F = F_{m-1}}$. This derivative is the **gradient** in gradient boost.
    - (B) fit a regression tree to the $r_{im}$ and call its leaves $R_{jm}$.
    - (C) for each leaf, $\gamma_{jm} = \underset{\gamma}{\operatorname{argmin}} \sum_{x_i \in R_{jm}} L(y_i, F_{m-1}(x_i) + \gamma)$.
    - (D) $F_m(x) = F_{m-1}(x) + \nu \sum_j \gamma_{jm} I(x \in R_{jm})$.

    **Step 3.** Output $F_M(x)$.

    Step 1 and step (C) are both "find the constant that minimizes the loss". **Drag the red marker** to do step 1 by hand: the total loss is shown live.
    Switch the loss to see why the residuals are called *pseudo*-residuals: with the **absolute** loss $|y - F|$ the best constant is the **median**, and $-\partial L/\partial F$ is only the **sign** of the residual.
    """)
    return


@app.cell
def loss_widget_class(anywidget, traitlets):
    class LossDragger(anywidget.AnyWidget):
        """Drag a constant prediction γ along the axis and watch the total loss."""

        _esm = r"""
    function render({ model, el }) {
      const W = 680, H = 260, PAD = 40, AX = 70, TOP2 = 110, H2 = 120;
      const NS = "http://www.w3.org/2000/svg";
      const svg = document.createElementNS(NS, "svg");
      svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
      Object.assign(svg.style, { width: "100%", maxWidth: W + "px", userSelect: "none", touchAction: "none" });
      el.appendChild(svg);
      const mk = (tag, attrs) => { const e = document.createElementNS(NS, tag); for (const k in attrs) e.setAttribute(k, attrs[k]); svg.appendChild(e); return e; };
      const toSvg = (evt) => { const p = svg.createSVGPoint(); p.x = evt.clientX; p.y = evt.clientY; return p.matrixTransform(svg.getScreenCTM().inverse()); };
      const lo = () => model.get("xmin"), hi = () => model.get("xmax");
      const sx = v => PAD + (v - lo()) / (hi() - lo()) * (W - 2 * PAD), ix = px => lo() + (px - PAD) / (W - 2 * PAD) * (hi() - lo());
      const total = g => model.get("values").reduce((s, y) => s + (model.get("loss") === "squared" ? 0.5 * (y - g) ** 2 : Math.abs(y - g)), 0);
      let drag = false;
      function draw() {
        const ys = model.get("values"), g = model.get("gamma");
        svg.innerHTML = "";
        mk("line", { x1: PAD, x2: W - PAD, y1: AX, y2: AX, stroke: "#888", "stroke-width": 2 });
        for (let v = Math.ceil(lo() / 10) * 10; v <= hi(); v += 10) mk("text", { x: sx(v), y: AX + 18, "text-anchor": "middle", "font-size": 11, fill: "currentColor" }).textContent = v;
        ys.forEach(y => { mk("line", { x1: sx(y), x2: sx(g), y1: AX - 22, y2: AX - 22, stroke: y - g < 0 ? "#2E86AB" : "#F18F01", "stroke-width": 2, opacity: 0.5 });
          mk("circle", { cx: sx(y), cy: AX - 22, r: 7, fill: "#6c5b7b" }); });
        const m = mk("polygon", { points: `${sx(g)},${AX - 4} ${sx(g) - 10},${AX - 44} ${sx(g) + 10},${AX - 44}`, fill: "#e4572e" });
        m.style.cursor = "ew-resize";
        m.addEventListener("pointerdown", e => { drag = true; svg.setPointerCapture(e.pointerId); });
        const N = 120, xs = Array.from({ length: N }, (_, k) => lo() + k * (hi() - lo()) / (N - 1)), ls = xs.map(total);
        const lmax = Math.max(...ls), lmin = Math.min(...ls), sy = v => TOP2 + H2 - (v - lmin) / (lmax - lmin || 1) * H2;
        mk("polyline", { points: xs.map((x, k) => `${sx(x)},${sy(ls[k])}`).join(" "), fill: "none", stroke: "#6c5b7b", "stroke-width": 2 });
        mk("circle", { cx: sx(g), cy: sy(total(g)), r: 7, fill: "#e4572e" });
        mk("text", { x: PAD, y: TOP2 - 6, "font-size": 12, fill: "currentColor" }).textContent = `total loss Σ L(y, γ) = ${total(g).toFixed(2)}   at γ = ${g.toFixed(2)}`;
      }
      svg.addEventListener("pointermove", e => { if (!drag) return; model.set("gamma", Math.round(Math.max(lo(), Math.min(hi(), ix(toSvg(e).x))) * 10) / 10); draw(); });
      const stop = () => { if (drag) { drag = false; model.save_changes(); } };
      svg.addEventListener("pointerup", stop); svg.addEventListener("pointerleave", stop);
      model.on("change:loss", draw); model.on("change:values", draw); draw();
    }
    export default { render };
    """
        values = traitlets.List(traitlets.Float()).tag(sync=True)
        gamma = traitlets.Float(60.0).tag(sync=True)
        loss = traitlets.Unicode("squared").tag(sync=True)
        xmin = traitlets.Float(40.0).tag(sync=True)
        xmax = traitlets.Float(100.0).tag(sync=True)

    return (LossDragger,)


@app.cell
def loss_choice(mo):
    loss_choice = mo.ui.radio(
        options={"squared: ½(y − F)²": "squared", "absolute: |y − F|": "absolute"},
        value="squared: ½(y − F)²",
        label="loss function",
        inline=True,
    )
    loss_choice
    return (loss_choice,)


@app.cell
def loss_drag(LossDragger, loss_choice, mo, reg_y):
    loss_drag = mo.ui.anywidget(
        LossDragger(values=reg_y.tolist(), loss=loss_choice.value, gamma=60.0)
    )
    loss_drag
    return (loss_drag,)


@app.cell
def loss_readout(loss_choice, loss_drag, mo, np, reg_y):
    _g = loss_drag.value["gamma"]
    _best = float(
        np.mean(reg_y) if loss_choice.value == "squared" else np.median(reg_y)
    )
    _pr = (reg_y - _g) if loss_choice.value == "squared" else np.sign(reg_y - _g)
    mo.md(
        f"Your γ: **{_g:.1f}** · the minimum is at **{_best:.2f}** "
        f"({'the mean' if loss_choice.value == 'squared' else 'the median'}) · "
        f"pseudo-residuals at your γ: {', '.join(f'{v:+.1f}' for v in _pr)}"
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Part 2's worked example, step by step

    Three people (the first three rows above): weights 88, 76, 56, so $F_0 = 73.3$. One stump (with only three rows, at least one leaf must hold two people), ν = 0.1.
    """)
    return


@app.cell
def part2_table(gb_regress, mo, np, pd):
    _X = np.array([[1.6, 0, 1, 0], [1.6, 1, 0, 1], [1.5, 1, 1, 0]])
    _y = np.array([88.0, 76.0, 56.0])
    _run = gb_regress(_X, _y, 2, 0.1, 2)
    _s1 = _run[1]
    _rows = pd.DataFrame(
        {
            "person": [
                "x₁ (1.6 m, Blue, M)",
                "x₂ (1.6 m, Green, F)",
                "x₃ (1.5 m, Blue, F)",
            ],
            "y": _y,
            "Step 1: F₀": _run[0]["F"].round(1),
            "(A) r_i1": _s1["r"].round(1),
            "(B) leaf R_j1": [
                f"R{list(_s1['gamma']).index(int(l)) + 1},1" for l in _s1["leaf"]
            ],
            "(C) γ_j1": [round(_s1["gamma"][int(l)], 1) for l in _s1["leaf"]],
            "(D) F₁ = F₀ + 0.1 γ": _s1["F"].round(1),
            "F₂ (after tree 2)": _run[2]["F"].round(1),
        }
    )
    mo.vstack(
        [
            mo.ui.table(_rows, selection=None),
            mo.md(
                "The video's numbers: r₁₁ = **14.7**, the two-person leaf γ = (14.7 + 2.7) / 2 = **8.7**, F₁(x₁) = 73.3 + 0.1 × 8.7 = **74.2**, F₁(x₃) = **71.6**."
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. Classification: boosting the log(odds) (Part 3)

    New data: does a person love the movie *Troll 2*, from whether they like popcorn, their age and their favorite color?
    Four of six love it. The first leaf is the logistic-regression version of the average, the **log(odds)**: $\log(4/2) = 0.69$.
    As a probability: $p = \frac{e^{0.69}}{1 + e^{0.69}} = 0.67$. (The video rounds both to 0.7; that they look equal is a coincidence.)

    Residuals are on the **probability** scale: observed (1 or 0) − 0.67. But the model adds trees on the **log(odds)** scale, so a leaf cannot just output the mean residual. It outputs

    $$\gamma = \frac{\sum \text{residuals}}{\sum \left[\text{previous } p \times (1 - \text{previous } p)\right]}$$

    The video uses a large ν = 0.8 for the demonstration (0.1 is more common) and trees with at most 3 leaves.
    """)
    return


@app.cell
def troll_table(mo, pd):
    troll_table = mo.ui.data_editor(
        pd.DataFrame(
            {
                "name": ["T1", "T2", "T3", "T4", "T5", "T6"],
                "likes popcorn": [True, True, False, True, False, False],
                "age": [12, 87, 44, 19, 32, 14],
                "color": ["Blue", "Green", "Blue", "Red", "Green", "Blue"],
                "loves Troll 2": [True, True, False, False, True, True],
            }
        )
    )
    cls_nu = mo.ui.slider(
        steps=[0.1, 0.3, 0.5, 0.8, 1.0],
        value=0.8,
        label="learning rate ν",
        show_value=True,
    )
    cls_rule = mo.ui.radio(
        options={
            "Σr / Σ p(1−p)  (correct)": "newton",
            "mean residual  (wrong)": "mean",
        },
        value="Σr / Σ p(1−p)  (correct)",
        label="leaf output",
        inline=True,
    )
    mo.vstack([troll_table, mo.hstack([cls_nu, cls_rule], justify="start")])
    return cls_nu, cls_rule, troll_table


@app.cell
def cls_states(cls_nu, cls_rule, gb_classify, mo, np, pd, troll_table):
    cls_df = pd.DataFrame(troll_table.value)
    cls_y = cls_df["loves Troll 2"].astype(bool).astype(float).to_numpy()
    mo.stop(
        cls_y.min() == cls_y.max(),
        mo.md("_Both answers (loves / does not love) are needed._"),
    )
    cls_X = np.c_[
        cls_df["likes popcorn"].astype(bool).astype(float),
        cls_df["age"].astype(float),
        *[(cls_df["color"] == c).astype(float) for c in ["Blue", "Green", "Red"]],
    ]
    cls_run = gb_classify(cls_X, cls_y, 40, cls_nu.value, 3, cls_rule.value)
    return cls_df, cls_run, cls_y


@app.cell
def cls_stepper(BoostStepper, cls_df, cls_run, cls_y, mo, np, sigmoid):
    def _caption(k, s):
        _p = sigmoid(s["F"])
        if k == 0:
            return f"single leaf: log(odds) = <b>{s['F'][0]:.2f}</b>, p = <b>{_p[0]:.2f}</b>"
        _ll = float(-np.sum(cls_y * np.log(_p) + (1 - cls_y) * np.log(1 - _p)))
        return f"leaf outputs (log-odds) {', '.join(f'{v:+.2f}' for v in s['gamma'].values())} · −log-likelihood = <b>{_ll:.2f}</b>"

    cls_stepper = mo.ui.anywidget(
        BoostStepper(
            states=[
                {"pred": sigmoid(s["F"]).round(4).tolist(), "caption": _caption(k, s)}
                for k, s in enumerate(cls_run)
            ],
            obs=cls_y.tolist(),
            names=[
                f"{n} ({'loves' if v else 'no'})" for n, v in zip(cls_df["name"], cls_y)
            ],
            xmin=0.0,
            xmax=1.0,
            unit="probability of loving Troll 2",
        )
    )
    cls_stepper
    return (cls_stepper,)


@app.cell
def cls_tree_view(cls_df, cls_run, cls_stepper, mo, pd, sigmoid):
    _i = cls_stepper.value["i"]
    if _i == 0:
        _out = mo.md("Step to tree 1 to see the leaves.")
    else:
        _s, _prev = cls_run[_i], cls_run[_i - 1]
        _pp = sigmoid(_prev["F"])
        _out = mo.ui.table(
            pd.DataFrame(
                {
                    "person": cls_df["name"],
                    "previous p": _pp.round(3),
                    "residual": _s["r"].round(3),
                    "p(1−p)": (_pp * (1 - _pp)).round(3),
                    "leaf": [
                        f"leaf {list(_s['gamma']).index(int(l)) + 1}"
                        for l in _s["leaf"]
                    ],
                    "leaf output (log-odds)": [
                        round(_s["gamma"][int(l)], 3) for l in _s["leaf"]
                    ],
                    "new log(odds)": _s["F"].round(3),
                    "new p": sigmoid(_s["F"]).round(3),
                }
            ),
            selection=None,
        )
    mo.vstack([mo.md(f"**Tree {_i} in detail**"), _out])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.callout(
        mo.md("""
    **Try this**

    1. Step to tree 1. The leaves are {T4}, {T2, T3} and {T1, T5, T6}, like the video. With the exact p = 2/3 the outputs are **−3.0, −0.75, 1.5** (the video, rounding p to 0.7, gets −3.3, −1, 1.4).
    2. Look at **T2**: after tree 1 its probability goes *down* to about 0.5, a worse prediction. One tree can hurt some people; that is a reason to build many trees.
    3. Switch the leaf output to **mean residual (wrong)**: the steps are far too small, because a probability residual of 0.33 is not a log(odds) change of 0.33.
    """),
        kind="info",
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4. Where Σr / Σp(1−p) comes from (Part 4)

    For classification the loss is the negative log-likelihood. Written with the log(odds) $F$ instead of $p$:

    $$L = -\,\text{observed} \times F + \log\!\left(1 + e^{F}\right), \qquad \frac{dL}{dF} = -\,\text{observed} + p, \qquad \frac{d^2L}{dF^2} = p(1 - p)$$

    So the pseudo-residual $-\,dL/dF$ is $\text{observed} - p$, exactly the residual from section 3.
    Step (C) asks for the γ that minimizes $L(y, F + \gamma)$. That is messy to solve directly, so the video uses a **second-order Taylor approximation**:

    $$L(y, F + \gamma) \approx L(y, F) + \frac{dL}{dF}\gamma + \tfrac12 \frac{d^2L}{dF^2}\gamma^2 \quad\Rightarrow\quad \gamma = \frac{-dL/dF}{d^2L/dF^2} = \frac{\text{observed} - p}{p(1-p)}$$

    With several people in a leaf, the Taylor polynomials add up, which gives $\gamma = \sum r / \sum p(1-p)$.
    Move the previous probability and compare the true loss with its parabola:
    """)
    return


@app.cell
def taylor_controls(mo):
    tay_p = mo.ui.slider(
        0.02,
        0.98,
        step=0.01,
        value=0.67,
        label="previous probability p",
        show_value=True,
    )
    tay_obs = mo.ui.radio(
        options={"loves (1)": 1, "does not (0)": 0},
        value="loves (1)",
        label="observed",
        inline=True,
    )
    mo.hstack([tay_p, tay_obs], justify="start")
    return tay_obs, tay_p


@app.cell
def taylor_chart(COLORS, alt, mo, np, pd, sigmoid, tay_obs, tay_p):
    _F0 = float(np.log(tay_p.value / (1 - tay_p.value)))
    _y = tay_obs.value
    _g = np.linspace(-6, 6, 241)
    _L = lambda F: -_y * F + np.log1p(np.exp(F))
    _p = sigmoid(_F0)
    _d1, _d2 = -_y + _p, _p * (1 - _p)
    _df = pd.concat(
        [
            pd.DataFrame(
                {"γ": _g, "loss": _L(_F0 + _g), "curve": "true loss L(y, F + γ)"}
            ),
            pd.DataFrame(
                {
                    "γ": _g,
                    "loss": _L(_F0) + _d1 * _g + 0.5 * _d2 * _g**2,
                    "curve": "2nd-order Taylor",
                }
            ),
        ]
    )
    _gstar = -_d1 / _d2
    _chart = (
        alt.Chart(_df)
        .mark_line(strokeWidth=3)
        .encode(
            x=alt.X("γ:Q", title="leaf output γ (log-odds)"),
            y=alt.Y("loss:Q", scale=alt.Scale(domain=[0, 6]), title="loss"),
            color=alt.Color(
                "curve:N",
                scale=alt.Scale(range=[COLORS["data"], COLORS["pos"]]),
                title=None,
            ),
        )
        .transform_filter("datum.loss <= 6")
        + alt.Chart(pd.DataFrame({"γ": [_gstar]}))
        .mark_rule(color=COLORS["pred"], strokeWidth=2)
        .encode(x="γ:Q")
    ).properties(
        width="container",
        height=260,
        title="Red line = Taylor step γ = (observed − p) / p(1 − p)",
    )
    mo.vstack(
        [
            _chart,
            mo.md(
                f"Residual = {_y} − {_p:.2f} = **{_y - _p:+.2f}**, p(1 − p) = **{_d2:.3f}**, γ = **{_gstar:+.2f}**. "
                "For one person who loves the movie at p = 0.67, this is the video's **1.5**."
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5. Sandbox: watch a boundary grow, tree by tree

    `scikit-learn`'s `GradientBoostingClassifier` runs exactly the algorithm above. First a check on the Troll 2 data (ν = 0.8, 3 leaves, 2 trees):
    """)
    return


@app.cell
def sk_check(cls_df, cls_run, mo, np, troll_table):
    from sklearn.ensemble import GradientBoostingClassifier

    _df = troll_table.value
    _X = np.c_[
        _df["likes popcorn"].astype(bool).astype(float),
        _df["age"].astype(float),
        *[(_df["color"] == c).astype(float) for c in ["Blue", "Green", "Red"]],
    ]
    _y = _df["loves Troll 2"].astype(bool).astype(int).to_numpy()
    _sk = GradientBoostingClassifier(
        n_estimators=2, learning_rate=0.8, max_leaf_nodes=3, random_state=0
    ).fit(_X, _y)
    _ours = np.asarray(cls_run[2]["F"]) if len(cls_run) > 2 else None
    _same = _ours is not None and np.allclose(_sk.decision_function(_X), _ours)
    mo.md(
        f"log(odds) after 2 trees, scikit-learn: {', '.join(f'{v:.3f}' for v in _sk.decision_function(_X))} · "
        f"this notebook: {', '.join(f'{v:.3f}' for v in _ours)} · identical: **{_same}** "
        f"(only when ν = 0.8 and the leaf rule is the correct one above)."
    )
    return (GradientBoostingClassifier,)


@app.cell
def sandbox_controls(mo):
    sb_n = mo.ui.slider(1, 200, step=1, value=10, label="trees", show_value=True)
    sb_nu = mo.ui.slider(
        steps=[0.03, 0.1, 0.3, 1.0], value=0.1, label="ν", show_value=True
    )
    sb_leaves = mo.ui.slider(
        2, 32, step=1, value=8, label="max leaves", show_value=True
    )
    sb_noise = mo.ui.slider(
        0.0, 0.5, step=0.05, value=0.3, label="noise in the data", show_value=True
    )
    mo.hstack([sb_n, sb_nu, sb_leaves, sb_noise], justify="start", wrap=True)
    return sb_leaves, sb_n, sb_noise, sb_nu


@app.cell
def sandbox(
    COLORS,
    GradientBoostingClassifier,
    alt,
    mo,
    np,
    pd,
    sb_leaves,
    sb_n,
    sb_noise,
    sb_nu,
):
    from sklearn.datasets import make_moons

    _X, _y = make_moons(400, noise=sb_noise.value, random_state=1)
    _Xtr, _ytr, _Xte, _yte = _X[:200], _y[:200], _X[200:], _y[200:]
    _m = GradientBoostingClassifier(
        n_estimators=200,
        learning_rate=sb_nu.value,
        max_leaf_nodes=sb_leaves.value,
        random_state=0,
    ).fit(_Xtr, _ytr)
    _gx, _gy = np.meshgrid(np.linspace(-1.6, 2.6, 60), np.linspace(-1.2, 1.7, 45))
    _grid = np.c_[_gx.ravel(), _gy.ravel()]
    _stage = list(_m.staged_predict_proba(_grid))[sb_n.value - 1][:, 1]
    _dx, _dy = 4.2 / 59, 2.9 / 44
    _surf = pd.DataFrame(
        {
            "x": _grid[:, 0] - _dx / 2,
            "x2": _grid[:, 0] + _dx / 2,
            "y": _grid[:, 1] - _dy / 2,
            "y2": _grid[:, 1] + _dy / 2,
            "p": _stage,
        }
    )
    _pts = pd.DataFrame({"x": _Xtr[:, 0], "y": _Xtr[:, 1], "class": _ytr.astype(str)})
    _chart = (
        alt.Chart(_surf)
        .mark_rect()
        .encode(
            x=alt.X("x:Q", scale=alt.Scale(domain=[-1.6, 2.6]), title=None),
            x2="x2:Q",
            y=alt.Y("y:Q", scale=alt.Scale(domain=[-1.2, 1.7]), title=None),
            y2="y2:Q",
            color=alt.Color(
                "p:Q",
                scale=alt.Scale(scheme="blueorange", domain=[0, 1]),
                title="p(class 1)",
            ),
        )
        + alt.Chart(_pts)
        .mark_circle(size=35, stroke="white", strokeWidth=0.5, opacity=1)
        .encode(
            x="x:Q",
            y="y:Q",
            color=alt.Color(
                "class:N",
                scale=alt.Scale(
                    domain=["0", "1"], range=[COLORS["neg"], COLORS["pos"]]
                ),
                legend=None,
            ),
        )
    ).properties(width=430, height=300, title=f"Probability after {sb_n.value} trees")
    _acc = pd.DataFrame(
        {
            "trees": np.arange(1, 201),
            "train": [float((p == _ytr).mean()) for p in _m.staged_predict(_Xtr)],
            "test": [float((p == _yte).mean()) for p in _m.staged_predict(_Xte)],
        }
    ).melt("trees", var_name="set", value_name="accuracy")
    _accchart = (
        alt.Chart(_acc)
        .mark_line()
        .encode(
            x="trees:Q",
            y=alt.Y("accuracy:Q", scale=alt.Scale(zero=False)),
            color=alt.Color(
                "set:N", scale=alt.Scale(range=[COLORS["pred"], COLORS["data"]])
            ),
        )
        + alt.Chart(pd.DataFrame({"trees": [sb_n.value]}))
        .mark_rule(color=COLORS["ghost"])
        .encode(x="trees:Q")
    ).properties(width=260, height=300, title="Accuracy vs trees")
    mo.hstack([_chart, _accchart], justify="start")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.callout(
        mo.md("""
    **Try this**

    1. Move **trees** from 1 to 200 with ν = 0.1: the boundary starts as a few blocks and slowly bends into the moon shape.
    2. Set **ν = 1** and **32 leaves**: training accuracy reaches 100% quickly while test accuracy drops: overfitting.
    3. Set **2 leaves** (stumps): each tree splits on one feature only, so the boundary is built from straight steps.
    """),
        kind="info",
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ## 6. Quiz
    """)
    return


@app.cell
def quiz(mo):
    quiz_questions = {
        "q1": (
            "For regression, the first leaf predicts…",
            ["the median", "the average of the target", "zero"],
            "the average of the target",
        ),
        "q2": (
            "Each new tree is fitted to…",
            ["the original target", "the (pseudo-)residuals", "random samples"],
            "the (pseudo-)residuals",
        ),
        "q3": (
            "Compared with AdaBoost, gradient boost…",
            [
                "uses only stumps",
                "scales all trees by the same learning rate",
                "gives each tree its own amount of say",
            ],
            "scales all trees by the same learning rate",
        ),
        "q4": ("71.2 + 0.1 × 16.8 = ?", ["88", "72.9", "71.4"], "72.9"),
        "q5": (
            "Why 'pseudo'-residuals?",
            [
                "they are random",
                "for other loss functions −dL/dF is not exactly observed − predicted",
                "they are always positive",
            ],
            "for other loss functions −dL/dF is not exactly observed − predicted",
        ),
        "q6": (
            "For classification, the first leaf is…",
            ["the share of 1s", "log(odds) of the data", "0.5"],
            "log(odds) of the data",
        ),
        "q7": (
            "A classification leaf outputs…",
            ["the mean residual", "Σ residuals / Σ p(1 − p)", "the majority class"],
            "Σ residuals / Σ p(1 − p)",
        ),
        "q8": (
            "Why use a small learning rate?",
            [
                "many small steps give lower variance on new data",
                "it makes each tree bigger",
                "it is faster",
            ],
            "many small steps give lower variance on new data",
        ),
    }
    quiz = mo.ui.dictionary(
        {k: mo.ui.dropdown(o, label=q) for k, (q, o, _a) in quiz_questions.items()}
    )
    reveal = mo.ui.switch(label="reveal answers")
    mo.vstack([quiz, reveal])
    return quiz, quiz_questions, reveal


@app.cell
def quiz_score(mo, quiz, quiz_questions, reveal):
    _score = sum(quiz.value[k] == a for k, (_q, _o, a) in quiz_questions.items())
    _rows = [
        f"| {q} | {quiz.value[k] or '–'} | {'✅' if quiz.value[k] == a else '❌'} {a if reveal.value else ''} |"
        for k, (q, _o, a) in quiz_questions.items()
    ]
    mo.vstack(
        [
            mo.stat(f"{_score} / {len(quiz_questions)}", label="score", bordered=True),
            mo.md("| question | your answer | |\n|---|---|---|\n" + "\n".join(_rows))
            if reveal.value
            else mo.md("_Flip **reveal answers** to see the correct ones._"),
        ]
    )
    return


@app.cell(hide_code=True)
def recap(mo):
    mo.md(r"""
    ## Recap

    | | regression | classification |
    |---|---|---|
    | loss | $\tfrac12(y - F)^2$ | $-yF + \log(1 + e^F)$, F = log(odds) |
    | Step 1: $F_0$ | average of y | log(odds) of the data |
    | (A) pseudo-residual $-\partial L/\partial F$ | $y - F$ | $y - p$ |
    | (B) tree | fitted to the residuals, 8–32 leaves typical | same |
    | (C) leaf output | mean residual | $\sum r / \sum p(1-p)$ (Taylor step) |
    | (D) update | $F + \nu\gamma$ | $F + \nu\gamma$, then $p = e^F / (1 + e^F)$ |

    | | AdaBoost | Gradient boost | XGBoost |
    |---|---|---|---|
    | first model | stump | one leaf (average / log-odds) | one leaf (0.5) |
    | trees | stumps | fixed max size | fixed max depth, built with similarity scores |
    | weight of a tree | own "amount of say" | same learning rate ν | same learning rate η, plus λ and γ regularization |
    """)
    return


if __name__ == "__main__":
    app.run()
