# /// script
# dependencies = [
#     "altair",
#     "anywidget",
#     "marimo",
#     "numpy",
#     "pandas",
#     "scikit-learn",
#     "traitlets",
#     "xgboost",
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

    return alt, anywidget, mo, np, pd, traitlets


@app.cell(hide_code=True)
def title(mo):
    mo.vstack(
        [
            mo.md("# XGBoost, built by hand: an explorable lesson"),
            mo.Html(
                '<iframe width="560" height="315" src="https://www.youtube.com/embed/videoseries?list=PLblh5JKOoLULU0irPgs1SnKO6wqVjKUsQ" title="StatQuest XGBoost playlist" frameborder="0" allowfullscreen></iframe>'
            ),
            mo.md("""Based on the **StatQuest XGBoost playlist** by Josh Starmer: *Part 1 Regression*, *Part 2 Classification*, *Part 3 Mathematical Details*, *Part 4 Crazy Cool Optimizations* and *XGBoost in Python from Start to Finish*.

    XGBoost builds many small trees. Each tree fits the **residuals** that the trees before it left behind, and each tree takes only a **small step** (η) toward the data.
    In this notebook you build the trees yourself: drag the data, change λ and γ, and watch similarity scores, gains, pruning and output values change.

    **Color language used throughout:** <span style="color:#6c5b7b">**purple = data**</span> ·
    <span style="color:#2E86AB">**blue = negative residual / class 0**</span> ·
    <span style="color:#F18F01">**orange = positive residual / class 1**</span> ·
    <span style="color:#e4572e">**red = predictions**</span> ·
    <span style="color:#999">**gray = pruned / previous state**</span>"""),
        ]
    )
    return


@app.cell
def xgb_core(np):
    COLORS = {
        "data": "#6c5b7b",
        "neg": "#2E86AB",
        "pos": "#F18F01",
        "pred": "#e4572e",
        "ghost": "#999999",
    }

    def build_tree(
        x, g, h, lam=0.0, max_depth=2, min_child_weight=0.0, depth=0, idx=None
    ):
        """One XGBoost tree on one feature. Part 3: everything comes from gradients g and Hessians h.

        similarity = (sum g)^2 / (sum h + lambda)     output = -sum g / (sum h + lambda)     cover = sum h
        """
        idx = np.arange(len(x)) if idx is None else idx
        _G, _H = g[idx].sum(), h[idx].sum()
        node = {
            "idx": idx,
            "G": _G,
            "H": _H,
            "sim": _G**2 / (_H + lam) if _H + lam > 0 else 0.0,
            "out": -_G / (_H + lam) if _H + lam > 0 else 0.0,
            "left": None,
            "right": None,
            "collapsed": False,
        }
        if depth >= max_depth:
            return node
        _xs = np.unique(x[idx])
        _best = None
        for _thr in (_xs[:-1] + _xs[1:]) / 2:  # candidate thresholds = midpoints
            _l, _r = idx[x[idx] < _thr], idx[x[idx] >= _thr]
            if h[_l].sum() < min_child_weight or h[_r].sum() < min_child_weight:
                continue  # cover too small: XGBoost does not allow this leaf
            _sl = (
                g[_l].sum() ** 2 / (h[_l].sum() + lam) if h[_l].sum() + lam > 0 else 0.0
            )
            _sr = (
                g[_r].sum() ** 2 / (h[_r].sum() + lam) if h[_r].sum() + lam > 0 else 0.0
            )
            _gain = _sl + _sr - node["sim"]
            if (
                _best is None or _gain >= _best[0] - 1e-12
            ):  # ties: keep the later threshold, like the video
                _best = (_gain, _thr, _l, _r)
        if _best is not None:
            node["gain"], node["thr"] = _best[0], _best[1]
            node["left"] = build_tree(
                x, g, h, lam, max_depth, min_child_weight, depth + 1, _best[2]
            )
            node["right"] = build_tree(
                x, g, h, lam, max_depth, min_child_weight, depth + 1, _best[3]
            )
        return node

    def is_leaf(node):
        return node["left"] is None or node["collapsed"]

    def prune(node, gamma):
        """Bottom-up: remove a branch when gain - gamma < 0, but only if its children are leaves."""
        if node["left"] is None:
            return node
        prune(node["left"], gamma)
        prune(node["right"], gamma)
        node["collapsed"] = (
            is_leaf(node["left"])
            and is_leaf(node["right"])
            and node["gain"] - gamma < 0
        )
        return node

    def tree_predict(node, xq):
        xq = np.asarray(xq, float)
        if is_leaf(node):
            return np.full(xq.shape, node["out"])
        return np.where(
            xq < node["thr"],
            tree_predict(node["left"], xq),
            tree_predict(node["right"], xq),
        )

    def sigmoid(z):
        return 1 / (1 + np.exp(-z))

    def grad_hess(y, F, task):
        """Part 3: regression -> g = -(y - p), h = 1.   classification -> g = -(y - p), h = p(1 - p), p = sigmoid(log-odds)."""
        if task == "regression":
            return -(y - F), np.ones_like(F)
        _p = sigmoid(F)
        return -(y - _p), _p * (1 - _p)

    def boost(
        x,
        y,
        task,
        n_trees,
        eta=0.3,
        lam=0.0,
        gamma=0.0,
        max_depth=2,
        min_child_weight=0.0,
        grid=None,
    ):
        """Plain XGBoost loop: initial prediction 0.5, then F <- F + eta * tree(x)."""
        x, y = np.asarray(x, float), np.asarray(y, float)
        _F0 = 0.5 if task == "regression" else 0.0  # p = 0.5  <=>  log(odds) = 0
        F = np.full(len(x), _F0)
        Fg = np.full(len(grid), _F0) if grid is not None else None
        hist, hist_grid, trees = [F.copy()], [None if Fg is None else Fg.copy()], []
        for _ in range(n_trees):
            _g, _h = grad_hess(y, F, task)
            _t = prune(build_tree(x, _g, _h, lam, max_depth, min_child_weight), gamma)
            trees.append(_t)
            F = F + eta * tree_predict(_t, x)
            hist.append(F.copy())
            if Fg is not None:
                Fg = Fg + eta * tree_predict(_t, grid)
                hist_grid.append(Fg.copy())
        return {"trees": trees, "F": hist, "F_grid": hist_grid}

    def tree_html(node, x, labels=None, fmt="{:+.2f}", show_cover=False):
        """Draw a tree as SVG. Pruned branches are shown in gray with dashed borders."""
        _boxes, _edges, _slot = [], [], [0]
        BW, BH, GX, GY = 168, 84, 14, 50

        def place(n, depth, faded):
            if n["left"] is None:
                _cx = _slot[0] * (BW + GX) + BW / 2
                _slot[0] += 1
            else:
                _a = place(n["left"], depth + 1, faded or n["collapsed"])
                _b = place(n["right"], depth + 1, faded or n["collapsed"])
                _cx = (_a + _b) / 2
                for _c, _side in ((_a, "yes"), (_b, "no")):
                    _edges.append((_cx, depth, _c, faded or n["collapsed"], _side))
            _boxes.append((n, _cx, depth, faded))
            return _cx

        place(node, 0, False)
        _depth = max(b[2] for b in _boxes) + 1
        W, H = max(_slot[0] * (BW + GX), BW + GX), _depth * (BH + GY)
        _out = [
            f'<svg viewBox="0 0 {W} {H}" style="width:100%;max-width:{W}px;font:12px sans-serif">'
        ]
        for _px, _d, _cx, _faded, _side in _edges:
            _y1, _y2 = _d * (BH + GY) + BH, (_d + 1) * (BH + GY)
            _col = "#bbb" if _faded else "#777"
            _out.append(
                f'<line x1="{_px}" y1="{_y1}" x2="{_cx}" y2="{_y2}" stroke="{_col}" stroke-width="2" {"stroke-dasharray=4,3" if _faded else ""}/>'
            )
            _out.append(
                f'<text x="{(_px + _cx) / 2 + (-14 if _side == "yes" else 4)}" y="{(_y1 + _y2) / 2}" fill="{_col}">{_side}</text>'
            )
        for n, _cx, _d, _faded in _boxes:
            _x0, _y0 = _cx - BW / 2, _d * (BH + GY)
            _leaf = is_leaf(n) and not _faded
            _stroke = "#bbb" if _faded else ("#e4572e" if _leaf else "#6c5b7b")
            _vals = labels[n["idx"]] if labels is not None else None
            _res = (
                ", ".join(fmt.format(v) for v in _vals)
                if _vals is not None and len(_vals) <= 4
                else f"{len(n['idx'])} obs"
            )
            _lines = [
                f"<tspan font-weight='bold'>{_res}</tspan>",
                f"Similarity = {n['sim']:.2f}",
            ]
            if show_cover:
                _lines.append(f"Cover = {n['H']:.2f}")
            if n["left"] is not None and not n["collapsed"]:
                _lines.append(f"x &lt; {n['thr']:g} · Gain = {n['gain']:.2f}")
            elif n["left"] is not None and n["collapsed"]:
                _lines.append(f"✂ pruned (Gain {n['gain']:.2f})")
            if _leaf:
                _lines.append(
                    f"<tspan fill='#e4572e' font-weight='bold'>Output = {n['out']:.2f}</tspan>"
                )
            _out.append(
                f'<rect x="{_x0}" y="{_y0}" width="{BW}" height="{BH}" rx="8" fill="rgba(128,128,128,0.08)" stroke="{_stroke}" stroke-width="2" {"stroke-dasharray=5,3" if _faded else ""}/>'
            )
            _tc = "#aaa" if _faded else "currentColor"
            for _k, _l in enumerate(_lines):
                _out.append(
                    f'<text x="{_cx}" y="{_y0 + 18 + _k * 16}" text-anchor="middle" fill="{_tc}">{_l}</text>'
                )
        _out.append("</svg>")
        return "".join(_out)

    return (
        COLORS,
        boost,
        build_tree,
        grad_hess,
        is_leaf,
        prune,
        sigmoid,
        tree_html,
        tree_predict,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. An XGBoost tree for regression (Part 1)

    The video's data: four **drug dosages** and how **effective** the drug was. XGBoost starts with a plain guess, the **initial prediction 0.5**,
    and measures how wrong it is with **residuals** = observed − predicted: $-10.5,\ 6.5,\ 7.5,\ -7.5$.

    Every XGBoost tree starts as one leaf that holds all residuals. Its quality is the **similarity score**:

    $$\text{Similarity} = \frac{\left(\sum \text{residuals}\right)^2}{\text{number of residuals} + \lambda}$$

    The residuals are summed **before** squaring. Residuals with different signs cancel, so a leaf of very different residuals scores low.
    A leaf of similar residuals (or one single residual) scores high. A split is good when it **increases** similarity:

    $$\text{Gain} = \text{Similarity}_\text{left} + \text{Similarity}_\text{right} - \text{Similarity}_\text{root}$$

    XGBoost tries every threshold (midpoints between dosages) and keeps the one with the **largest gain**. It then does the same for each child, up to `max_depth` (the video uses 2; the default is 6).
    """)
    return


@app.cell
def dosage_widget_class(anywidget, traitlets):
    class DosagePoints(anywidget.AnyWidget):
        """Drag points in 2D. Double-click empty space to add a point, double-click a point to remove it."""

        _esm = r"""
    function render({ model, el }) {
      const W = 640, H = 300, PAD = 40, XMIN = 0, XMAX = 40;
      const NS = "http://www.w3.org/2000/svg";
      const svg = document.createElementNS(NS, "svg");
      svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
      Object.assign(svg.style, { width: "100%", maxWidth: W + "px", userSelect: "none", touchAction: "none" });
      el.appendChild(svg);
      const mk = (tag, attrs) => { const e = document.createElementNS(NS, tag); for (const k in attrs) e.setAttribute(k, attrs[k]); svg.appendChild(e); return e; };
      const toSvg = (evt) => { const p = svg.createSVGPoint(); p.x = evt.clientX; p.y = evt.clientY; return p.matrixTransform(svg.getScreenCTM().inverse()); };
      const YMIN = () => model.get("ymin"), YMAX = () => model.get("ymax");
      const sx = v => PAD + (v - XMIN) / (XMAX - XMIN) * (W - 2 * PAD);
      const sy = v => H - PAD - (v - YMIN()) / (YMAX() - YMIN()) * (H - 2 * PAD);
      const ix = px => XMIN + (px - PAD) / (W - 2 * PAD) * (XMAX - XMIN);
      const iy = py => YMIN() + (H - PAD - py) / (H - 2 * PAD) * (YMAX() - YMIN());
      let drag = -1;
      function draw() {
        const pts = model.get("points"), base = model.get("base");
        svg.innerHTML = "";
        for (let v = Math.ceil(YMIN() / 5) * 5; v <= YMAX(); v += 5) {
          mk("line", { x1: PAD, x2: W - PAD, y1: sy(v), y2: sy(v), stroke: "rgba(128,128,128,0.2)" });
          mk("text", { x: PAD - 6, y: sy(v) + 4, "text-anchor": "end", "font-size": 11, fill: "currentColor" }).textContent = v;
        }
        for (let v = 0; v <= XMAX; v += 5) mk("text", { x: sx(v), y: H - PAD + 16, "text-anchor": "middle", "font-size": 11, fill: "currentColor" }).textContent = v;
        mk("text", { x: W / 2, y: H - 6, "text-anchor": "middle", "font-size": 12, fill: "currentColor" }).textContent = "drug dosage";
        mk("text", { x: 12, y: PAD - 14, "font-size": 12, fill: "currentColor" }).textContent = "drug effectiveness";
        mk("line", { x1: PAD, x2: W - PAD, y1: sy(base), y2: sy(base), stroke: "#e4572e", "stroke-width": 2, "stroke-dasharray": "6,4" });
        mk("text", { x: W - PAD, y: sy(base) - 6, "text-anchor": "end", "font-size": 11, fill: "#e4572e" }).textContent = `initial prediction ${base}`;
        pts.forEach(([x, y], i) => {
          const r = y - base;
          mk("line", { x1: sx(x), x2: sx(x), y1: sy(base), y2: sy(y), stroke: r < 0 ? "#2E86AB" : "#F18F01", "stroke-width": 3 });
          mk("text", { x: sx(x) + 10, y: (sy(base) + sy(y)) / 2 + 4, "font-size": 11, fill: r < 0 ? "#2E86AB" : "#F18F01" }).textContent = (r >= 0 ? "+" : "") + r.toFixed(1);
          const c = mk("circle", { cx: sx(x), cy: sy(y), r: 9, fill: "#6c5b7b", stroke: "#fff", "stroke-width": 2 });
          c.style.cursor = "grab";
          c.addEventListener("pointerdown", e => { drag = i; svg.setPointerCapture(e.pointerId); });
          c.addEventListener("dblclick", e => { e.stopPropagation(); const a = [...model.get("points")];
            if (a.length > 2) { a.splice(i, 1); model.set("points", a); model.save_changes(); } });
        });
      }
      svg.addEventListener("dblclick", e => { const p = toSvg(e);
        model.set("points", [...model.get("points"), [Math.round(ix(p.x)), Math.round(iy(p.y) * 2) / 2]]); model.save_changes(); });
      svg.addEventListener("pointermove", e => {
        if (drag < 0) return;
        const p = toSvg(e), a = model.get("points").map(q => [...q]);
        a[drag] = [Math.max(XMIN + 1, Math.min(XMAX - 1, Math.round(ix(p.x)))), Math.max(YMIN(), Math.min(YMAX(), Math.round(iy(p.y) * 2) / 2))];
        model.set("points", a); draw();
      });
      const stop = () => { if (drag >= 0) { drag = -1; model.save_changes(); } };
      svg.addEventListener("pointerup", stop); svg.addEventListener("pointerleave", stop);
      model.on("change:points", draw); draw();
    }
    export default { render };
    """
        points = traitlets.List(traitlets.List(traitlets.Float())).tag(sync=True)
        base = traitlets.Float(0.5).tag(sync=True)
        ymin = traitlets.Float(-15.0).tag(sync=True)
        ymax = traitlets.Float(15.0).tag(sync=True)

    return (DosagePoints,)


@app.cell
def reg_controls(mo):
    reg_lambda = mo.ui.slider(
        0, 10, step=0.5, value=0, label="λ (lambda, regularization)", show_value=True
    )
    reg_gamma = mo.ui.slider(
        0, 200, step=5, value=0, label="γ (gamma, pruning)", show_value=True
    )
    reg_eta = mo.ui.slider(
        0.05, 1, step=0.05, value=0.3, label="η (eta, learning rate)", show_value=True
    )
    return reg_eta, reg_gamma, reg_lambda


@app.cell
def reg_points(DosagePoints, mo):
    reg_points = mo.ui.anywidget(
        DosagePoints(points=[[10.0, -10.0], [20.0, 7.0], [25.0, 8.0], [35.0, -7.0]])
    )
    mo.vstack(
        [
            mo.md(
                "**Drag the dosages.** Double-click empty space to add one; double-click a point to remove it. The sticks are the residuals."
            ),
            reg_points,
        ]
    )
    return (reg_points,)


@app.cell
def reg_tree(
    build_tree, grad_hess, mo, np, prune, reg_gamma, reg_lambda, reg_points, tree_html
):
    reg_x = np.array([p[0] for p in reg_points.value["points"]])
    reg_y = np.array([p[1] for p in reg_points.value["points"]])
    reg_res = reg_y - 0.5
    _g, _h = grad_hess(reg_y, np.full(len(reg_y), 0.5), "regression")
    reg_tree_root = prune(
        build_tree(reg_x, _g, _h, lam=reg_lambda.value, max_depth=2), reg_gamma.value
    )
    mo.vstack(
        [
            mo.hstack([reg_lambda, reg_gamma], justify="start"),
            mo.Html(tree_html(reg_tree_root, reg_x, labels=reg_res, fmt="{:+.1f}")),
        ]
    )
    return reg_res, reg_tree_root, reg_x, reg_y


@app.cell
def reg_gain_chart(COLORS, alt, mo, np, pd, reg_lambda, reg_res, reg_x):
    def _sim(r, lam):
        return r.sum() ** 2 / (len(r) + lam) if len(r) + lam > 0 else 0.0

    _xs = np.unique(reg_x)
    _rows = []
    for _thr in (_xs[:-1] + _xs[1:]) / 2:
        _l, _r = reg_res[reg_x < _thr], reg_res[reg_x >= _thr]
        _rows.append(
            {
                "threshold": f"dosage < {_thr:g}",
                "thr": _thr,
                "gain": _sim(_l, reg_lambda.value)
                + _sim(_r, reg_lambda.value)
                - _sim(reg_res, reg_lambda.value),
            }
        )
    _df = pd.DataFrame(_rows)
    _best = _df["gain"].max()
    _chart = (
        alt.Chart(_df)
        .mark_bar()
        .encode(
            x=alt.X("threshold:N", sort=alt.SortField("thr"), title=None),
            y=alt.Y("gain:Q", title="Gain"),
            color=alt.condition(
                alt.datum.gain >= _best - 1e-9,
                alt.value(COLORS["pred"]),
                alt.value(COLORS["ghost"]),
            ),
            tooltip=["threshold", alt.Tooltip("gain:Q", format=".2f")],
        )
        .properties(
            width="container",
            height=200,
            title="Root: gain for every candidate threshold (red = chosen)",
        )
    )
    mo.ui.altair_chart(_chart)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.callout(
        mo.md("""
    **Try this**

    1. With the default data, check the video's numbers: root similarity **4**, best root split *dosage < 15* with gain **120.33**, then *dosage < 30* with gain **140.17**.
    2. Set **λ = 1**. The root similarity drops to 3.2 (×8/10) and the left leaf to 55.12 (×1/2). λ hits **small** leaves hardest. The root gain falls to **62.48**.
    3. Set **γ = 130** with λ = 0. The 140.17 branch stays (140.17 − 130 > 0), so the root stays too, even though 120.33 < 130. Then try **γ = 150**: everything is pruned.
    4. Keep γ = 130 and set λ = 1: now the whole tree is pruned. A larger λ makes pruning **easier**.
    """),
        kind="info",
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### γ = 0 does *not* turn pruning off

    Pruning removes a branch when $\text{Gain} - \gamma < 0$. With λ > 0, a split can have a **negative gain**, and then it is pruned even with γ = 0.
    The video shows this with a branch of similarity 65.3 whose children have 21.12 and 28.12: gain = −16.06.
    **Try:** with λ = 1 and γ = 0, drag the points so that the residuals in one branch have mixed signs, and watch a gray ✂ appear.

    ### Output values and the learning rate

    Each leaf predicts an **output value**. It is the similarity score without the square:

    $$\text{Output} = \frac{\sum \text{residuals}}{\text{number of residuals} + \lambda}$$

    With λ = 0 this is the mean of the residuals in the leaf. With λ > 0 it shrinks toward 0. The new prediction takes only a small step in that direction:

    $$\text{prediction} = 0.5 + \eta \times \text{Output} \qquad (\eta = 0.3 \text{ by default})$$

    For dosage 10: $0.5 + 0.3 \times (-10.5) = -2.65$. For dosage 20: $0.5 + 0.3 \times 7 = 2.6$. Every residual gets smaller.
    """)
    return


@app.cell
def reg_step_chart(
    COLORS, alt, mo, np, pd, reg_eta, reg_tree_root, reg_x, reg_y, tree_predict
):
    _grid = np.linspace(0, 40, 401)
    _pred = 0.5 + reg_eta.value * tree_predict(reg_tree_root, _grid)
    _pred_pts = 0.5 + reg_eta.value * tree_predict(reg_tree_root, reg_x)
    _line = pd.DataFrame({"dosage": _grid, "prediction": _pred})
    _pts = pd.DataFrame(
        {
            "dosage": reg_x,
            "effectiveness": reg_y,
            "new prediction": _pred_pts,
            "old residual": reg_y - 0.5,
            "new residual": reg_y - _pred_pts,
        }
    )
    _base = (
        alt.Chart(pd.DataFrame({"y": [0.5]}))
        .mark_rule(strokeDash=[6, 4], color=COLORS["ghost"])
        .encode(y="y:Q")
    )
    _chart = (
        _base
        + alt.Chart(_pts)
        .mark_rule(color=COLORS["pred"], opacity=0.5)
        .encode(x="dosage:Q", y="effectiveness:Q", y2="new prediction:Q")
        + alt.Chart(_line)
        .mark_line(color=COLORS["pred"], strokeWidth=3)
        .encode(
            x=alt.X("dosage:Q", title="drug dosage"),
            y=alt.Y("prediction:Q", title="drug effectiveness"),
        )
        + alt.Chart(_pts)
        .mark_circle(size=120, color=COLORS["data"], opacity=1)
        .encode(x="dosage:Q", y="effectiveness:Q", tooltip=list(_pts.columns))
    ).properties(
        width="container",
        height=260,
        title="Gray dashed = 0.5 · red = 0.5 + η × output · thin red lines = new residuals",
    )
    _sse0, _sse1 = (
        float((_pts["old residual"] ** 2).sum()),
        float((_pts["new residual"] ** 2).sum()),
    )
    mo.vstack(
        [
            reg_eta,
            _chart,
            mo.hstack(
                [
                    mo.stat(f"{_sse0:.1f}", label="Σ residual² before", bordered=True),
                    mo.stat(
                        f"{_sse1:.1f}",
                        label="Σ residual² after one tree",
                        bordered=True,
                        direction="decrease" if _sse1 < _sse0 else "increase",
                    ),
                ],
                justify="start",
            ),
            mo.ui.table(_pts.round(2), selection=None),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Many trees: boosting

    One tree takes a small step. XGBoost repeats: compute new residuals, build a new tree on **them**, add $\eta \times$ its output, and so on,
    until the residuals are very small or the maximum number of trees is reached.

    Here the dosages form a bigger dataset: low and high dosages do little, medium dosages work. Move the **number of trees** slider and watch the red curve
    climb toward the data. The gray curve is the model with one tree fewer.
    """)
    return


@app.cell
def boost_controls(mo):
    boost_n = mo.ui.slider(
        0, 80, step=1, value=5, label="number of trees", show_value=True
    )
    boost_eta = mo.ui.slider(0.05, 1, step=0.05, value=0.3, label="η", show_value=True)
    boost_lambda = mo.ui.slider(0, 20, step=0.5, value=1, label="λ", show_value=True)
    boost_gamma = mo.ui.slider(0, 100, step=1, value=0, label="γ", show_value=True)
    boost_depth = mo.ui.slider(
        1, 6, step=1, value=2, label="max_depth", show_value=True
    )
    mo.vstack(
        [
            mo.hstack([boost_n, boost_eta], justify="start"),
            mo.hstack([boost_lambda, boost_gamma, boost_depth], justify="start"),
        ]
    )
    return boost_depth, boost_eta, boost_gamma, boost_lambda, boost_n


@app.cell
def boost_data(np):
    _rng = np.random.default_rng(3)
    boost_x = np.sort(_rng.uniform(1, 39, 40).round(1))
    boost_y = (
        20 * np.exp(-(((boost_x - 22) / 6) ** 2)) - 3 + _rng.normal(0, 1.8, 40)
    ).round(1)
    return boost_x, boost_y


@app.cell
def boost_chart(
    COLORS,
    alt,
    boost,
    boost_depth,
    boost_eta,
    boost_gamma,
    boost_lambda,
    boost_n,
    boost_x,
    boost_y,
    mo,
    np,
    pd,
):
    _grid = np.linspace(0, 40, 401)
    _fit = boost(
        boost_x,
        boost_y,
        "regression",
        80,
        boost_eta.value,
        boost_lambda.value,
        boost_gamma.value,
        boost_depth.value,
        grid=_grid,
    )
    _t = boost_n.value
    _curves = pd.concat(
        [
            pd.DataFrame(
                {
                    "dosage": _grid,
                    "prediction": _fit["F_grid"][max(_t - 1, 0)],
                    "model": "previous",
                }
            ),
            pd.DataFrame(
                {
                    "dosage": _grid,
                    "prediction": _fit["F_grid"][_t],
                    "model": f"{_t} trees",
                }
            ),
        ]
    )
    _fitchart = (
        alt.Chart(pd.DataFrame({"dosage": boost_x, "effectiveness": boost_y}))
        .mark_circle(size=60, color=COLORS["data"])
        .encode(
            x=alt.X("dosage:Q", title="drug dosage"),
            y=alt.Y("effectiveness:Q", title="drug effectiveness"),
        )
        + alt.Chart(_curves)
        .mark_line(strokeWidth=3)
        .encode(
            x="dosage:Q",
            y="prediction:Q",
            color=alt.Color(
                "model:N",
                scale=alt.Scale(
                    domain=["previous", f"{_t} trees"],
                    range=[COLORS["ghost"], COLORS["pred"]],
                ),
                title=None,
            ),
        )
    ).properties(width=420, height=260, title="Prediction after each tree")
    _mse = pd.DataFrame(
        {
            "trees": np.arange(81),
            "MSE": [float(np.mean((boost_y - F) ** 2)) for F in _fit["F"]],
        }
    )
    _losschart = (
        alt.Chart(_mse)
        .mark_line(color=COLORS["pred"])
        .encode(x="trees:Q", y=alt.Y("MSE:Q", scale=alt.Scale(type="log")))
        + alt.Chart(pd.DataFrame({"trees": [_t]}))
        .mark_rule(color=COLORS["data"])
        .encode(x="trees:Q")
    ).properties(width=220, height=260, title="Training error (log scale)")
    mo.hstack([_fitchart, _losschart], justify="start")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.callout(
        mo.md("""
    **Try this**

    1. Step from 0 to 1 to 2 trees: each tree adds a small step function.
    2. Set **η = 1**: the curve jumps to the data much faster, and with deep trees it also chases the noise. A small η needs more trees but generalizes better.
    3. Raise **γ** to about 40: small splits are pruned, so the curve stays smooth and stops improving after some trees. Raise **λ**: every step shrinks.
    """),
        kind="info",
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. Classification (Part 2)

    Now the target is **effective (1)** or **not effective (0)**. The initial prediction is still 0.5, now a **probability**, and residuals are $y - p$.
    Only the denominator of the similarity score changes. It uses the **previous probability** of each observation:

    $$\text{Similarity} = \frac{\left(\sum \text{residuals}\right)^2}{\sum \left[p_i\,(1-p_i)\right] + \lambda}
    \qquad
    \text{Output} = \frac{\sum \text{residuals}}{\sum \left[p_i\,(1-p_i)\right] + \lambda}$$

    The denominator without λ is the **cover**. XGBoost does not allow a leaf whose cover is below `min_child_weight` (default **1**).
    With p = 0.5 each observation has cover 0.25, so with the default nothing can split. Like the video, this example starts with `min_child_weight = 0`.

    **Click a point** to change its class, drag it sideways, double-click empty space to add one.
    """)
    return


@app.cell
def label_widget_class(anywidget, traitlets):
    class LabelLine(anywidget.AnyWidget):
        """Points on a dosage line with class 0/1. Click toggles the class, drag moves, double-click adds/removes."""

        _esm = r"""
    function render({ model, el }) {
      const W = 640, H = 130, PAD = 40, XMIN = 0, XMAX = 20, Y0 = 70;
      const NS = "http://www.w3.org/2000/svg";
      const svg = document.createElementNS(NS, "svg");
      svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
      Object.assign(svg.style, { width: "100%", maxWidth: W + "px", userSelect: "none", touchAction: "none" });
      el.appendChild(svg);
      const mk = (tag, attrs) => { const e = document.createElementNS(NS, tag); for (const k in attrs) e.setAttribute(k, attrs[k]); svg.appendChild(e); return e; };
      const toSvg = (evt) => { const p = svg.createSVGPoint(); p.x = evt.clientX; p.y = evt.clientY; return p.matrixTransform(svg.getScreenCTM().inverse()); };
      const sx = v => PAD + (v - XMIN) / (XMAX - XMIN) * (W - 2 * PAD);
      const ix = px => XMIN + (px - PAD) / (W - 2 * PAD) * (XMAX - XMIN);
      let drag = -1, moved = false;
      function draw() {
        svg.innerHTML = "";
        mk("line", { x1: PAD, x2: W - PAD, y1: Y0, y2: Y0, stroke: "#888", "stroke-width": 2 });
        for (let v = 0; v <= XMAX; v += 2) mk("text", { x: sx(v), y: Y0 + 34, "text-anchor": "middle", "font-size": 11, fill: "currentColor" }).textContent = v;
        mk("text", { x: W / 2, y: H - 4, "text-anchor": "middle", "font-size": 12, fill: "currentColor" }).textContent = "drug dosage  (orange = effective, 1 · blue = not effective, 0)";
        model.get("points").forEach(([x, lab], i) => {
          const c = mk("circle", { cx: sx(x), cy: Y0, r: 11, fill: lab > 0.5 ? "#F18F01" : "#2E86AB", stroke: "#fff", "stroke-width": 2 });
          c.style.cursor = "pointer";
          c.addEventListener("pointerdown", e => { drag = i; moved = false; svg.setPointerCapture(e.pointerId); });
          c.addEventListener("dblclick", e => { e.stopPropagation(); const a = [...model.get("points")];
            if (a.length > 2) { a.splice(i, 1); model.set("points", a); model.save_changes(); } });
        });
      }
      svg.addEventListener("dblclick", e => { const x = Math.round(ix(toSvg(e).x) * 2) / 2;
        model.set("points", [...model.get("points"), [x, 1]]); model.save_changes(); });
      svg.addEventListener("pointermove", e => {
        if (drag < 0) return;
        const a = model.get("points").map(q => [...q]);
        const nx = Math.max(XMIN + 0.5, Math.min(XMAX - 0.5, Math.round(ix(toSvg(e).x) * 2) / 2));
        if (nx !== a[drag][0]) { moved = true; a[drag][0] = nx; model.set("points", a); draw(); }
      });
      svg.addEventListener("pointerup", () => {
        if (drag < 0) return;
        if (!moved) { const a = model.get("points").map(q => [...q]); a[drag][1] = 1 - a[drag][1]; model.set("points", a); }
        drag = -1; model.save_changes(); draw();
      });
      model.on("change:points", draw); draw();
    }
    export default { render };
    """
        points = traitlets.List(traitlets.List(traitlets.Float())).tag(sync=True)

    return (LabelLine,)


@app.cell
def cls_points(LabelLine, mo):
    cls_points = mo.ui.anywidget(
        LabelLine(points=[[2.0, 0.0], [8.0, 1.0], [12.0, 1.0], [18.0, 0.0]])
    )
    cls_lambda = mo.ui.slider(0, 5, step=0.5, value=0, label="λ", show_value=True)
    cls_gamma = mo.ui.slider(0, 4, step=0.1, value=0, label="γ", show_value=True)
    cls_mcw = mo.ui.slider(
        0,
        1.5,
        step=0.05,
        value=0,
        label="min_child_weight (minimum cover)",
        show_value=True,
    )
    mo.vstack(
        [cls_points, mo.hstack([cls_lambda, cls_gamma, cls_mcw], justify="start")]
    )
    return cls_gamma, cls_lambda, cls_mcw, cls_points


@app.cell
def cls_tree(
    build_tree,
    cls_gamma,
    cls_lambda,
    cls_mcw,
    cls_points,
    grad_hess,
    mo,
    np,
    prune,
    tree_html,
):
    cls_x = np.array([p[0] for p in cls_points.value["points"]])
    cls_y = np.array([p[1] for p in cls_points.value["points"]])
    _g, _h = grad_hess(cls_y, np.zeros(len(cls_y)), "classification")
    cls_tree_root = prune(
        build_tree(
            cls_x,
            _g,
            _h,
            lam=cls_lambda.value,
            max_depth=2,
            min_child_weight=cls_mcw.value,
        ),
        cls_gamma.value,
    )
    mo.Html(
        tree_html(
            cls_tree_root, cls_x, labels=cls_y - 0.5, fmt="{:+.1f}", show_cover=True
        )
    )
    return cls_tree_root, cls_x, cls_y


@app.cell(hide_code=True)
def _(mo):
    mo.callout(
        mo.md("""
    **Try this**

    1. Default data: the best root split is *dosage < 15* (gain **1.33**), then *dosage < 5* (gain **2.66**). Leaf outputs are **−2, 2, −2**.
    2. Set **min_child_weight = 1** (the XGBoost default): the tree cannot split, because every cover is below 1.
    3. Set **γ = 2**: the 2.66 branch stays. **γ = 3**: everything is pruned.
    4. Set **λ = 1**: the one-residual leaf output drops from −2 to **−0.4**, but the two-residual leaf only from 2 to **0.67**. λ shrinks small leaves most.
    """),
        kind="info",
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### From output values to probabilities

    The output values are in **log(odds)**, not in probability. The initial probability 0.5 is first converted: $\log\frac{0.5}{1-0.5} = 0$. Then

    $$\log(\text{odds})_\text{new} = 0 + \eta \times \text{Output}, \qquad p = \frac{e^{\log(\text{odds})}}{1 + e^{\log(\text{odds})}}$$

    **Predict first:** with the default data and η = 0.3, what is the new probability that the drug works for **dosage 8**?
    """)
    return


@app.cell
def cls_guess(mo):
    cls_guess_slider = mo.ui.slider(
        0, 1, step=0.01, value=0.5, label="your guess for p(dosage 8)", show_value=True
    )
    cls_lock = mo.ui.run_button(label="Lock in guess")
    mo.hstack([cls_guess_slider, cls_lock], justify="start")
    return cls_guess_slider, cls_lock


@app.cell
def cls_reveal(
    cls_guess_slider,
    cls_lock,
    cls_tree_root,
    cls_x,
    cls_y,
    mo,
    pd,
    reg_eta,
    sigmoid,
    tree_predict,
):
    mo.stop(
        not cls_lock.value,
        mo.md("_Make your guess, then lock it in to see the table._"),
    )
    _out = tree_predict(cls_tree_root, cls_x)
    _lo = 0 + reg_eta.value * _out
    _df = pd.DataFrame(
        {
            "dosage": cls_x,
            "class": cls_y.astype(int),
            "residual": cls_y - 0.5,
            "leaf output": _out,
            "new log(odds)": _lo,
            "new p": sigmoid(_lo),
        }
    ).sort_values("dosage")
    _p8 = float(sigmoid(0.3 * tree_predict(cls_tree_root, [8.0])[0]))
    _err = abs(cls_guess_slider.value - _p8)
    mo.vstack(
        [
            mo.md(
                f"True value (η = 0.3): **p = {_p8:.2f}**. Your guess was off by {_err:.2f} {'🎯' if _err < 0.05 else ''}. "
                f"The table uses η = {reg_eta.value} from section 1."
            ),
            mo.ui.table(_df.round(3), selection=None),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    For the **second** tree, each observation has its own previous probability, so $p_i(1-p_i)$ differs per row: confident rows count less in the denominator.
    Watch boosting push the probability curve toward the classes:
    """)
    return


@app.cell
def cls_boost_controls(mo):
    cls_boost_n = mo.ui.slider(
        0, 60, step=1, value=3, label="number of trees", show_value=True
    )
    cls_boost_mcw = mo.ui.slider(
        0, 3, step=0.1, value=1, label="min_child_weight", show_value=True
    )
    mo.hstack([cls_boost_n, cls_boost_mcw], justify="start")
    return cls_boost_mcw, cls_boost_n


@app.cell
def cls_boost_chart(
    COLORS, alt, boost, cls_boost_mcw, cls_boost_n, mo, np, pd, sigmoid
):
    _rng = np.random.default_rng(11)
    _x = np.sort(_rng.uniform(0.5, 19.5, 60).round(1))
    _y = ((_x > 5) & (_x < 14)).astype(float)
    _flip = _rng.random(60) < 0.1
    _y[_flip] = 1 - _y[_flip]
    _grid = np.linspace(0, 20, 401)
    _fit = boost(
        _x, _y, "classification", 60, 0.3, 1.0, 0.0, 2, cls_boost_mcw.value, grid=_grid
    )
    _t = cls_boost_n.value
    _curve = pd.concat(
        [
            pd.DataFrame(
                {
                    "dosage": _grid,
                    "p": sigmoid(_fit["F_grid"][max(_t - 1, 0)]),
                    "model": "previous",
                }
            ),
            pd.DataFrame(
                {
                    "dosage": _grid,
                    "p": sigmoid(_fit["F_grid"][_t]),
                    "model": f"{_t} trees",
                }
            ),
        ]
    )
    _pts = pd.DataFrame(
        {
            "dosage": _x,
            "effective": _y,
            "class": np.where(_y > 0.5, "1", "0"),
            "jitter": _y + _rng.uniform(-0.03, 0.03, 60),
        }
    )
    _chart = (
        alt.Chart(_pts)
        .mark_circle(size=50, opacity=0.8)
        .encode(
            x=alt.X("dosage:Q", title="drug dosage"),
            y=alt.Y("jitter:Q", title="p(effective)"),
            color=alt.Color(
                "class:N",
                scale=alt.Scale(
                    domain=["0", "1"], range=[COLORS["neg"], COLORS["pos"]]
                ),
            ),
        )
        + alt.Chart(_curve)
        .mark_line(strokeWidth=3)
        .encode(
            x="dosage:Q",
            y="p:Q",
            strokeDash=alt.StrokeDash("model:N", title=None),
            color=alt.value(COLORS["pred"]),
        )
    ).properties(
        width="container",
        height=260,
        title="Probability after each tree (η = 0.3, λ = 1); dashed = previous",
    )
    _acc = float(np.mean((sigmoid(_fit["F"][_t]) > 0.5) == (_y > 0.5)))
    mo.vstack(
        [_chart, mo.stat(f"{_acc:.0%}", label="training accuracy", bordered=True)]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4. Where the formulas come from (Part 3)

    XGBoost picks the output value $O$ of a leaf by minimizing a **loss plus a ridge-like penalty**:

    $$\sum_i L\big(y_i,\ p_i^0 + O\big) + \tfrac12 \lambda O^2$$

    (The paper also has a $\gamma T$ term, but pruning happens after the tree is built, so it can be left out here.)

    XGBoost replaces the loss with a **second-order Taylor approximation** around the previous prediction:

    $$L(y, p^0 + O) \approx L(y, p^0) + g\,O + \tfrac12 h\,O^2, \qquad g = \frac{\partial L}{\partial p},\ \ h = \frac{\partial^2 L}{\partial p^2}$$

    That is a parabola in $O$. Set its derivative to 0, and two results fall out for **any** loss:

    $$O^* = \frac{-\sum g_i}{\sum h_i + \lambda} \qquad\qquad \text{Similarity} = \frac{\left(\sum g_i\right)^2}{\sum h_i + \lambda}$$

    (The manuscript's similarity has a factor ½; implementations drop it because only relative values matter.)

    | loss | $g$ | $h$ (= cover per row) |
    |---|---|---|
    | regression, $\tfrac12 (y-p)^2$ | $-(y - p)$, the negative residual | $1$ |
    | classification, negative log-likelihood | $-(y - p)$ | $p(1-p)$ |

    Put these in and you get exactly the formulas from sections 1 and 3. The `build_tree` function in this notebook only uses $g$ and $h$, so the same code serves both tasks.
    """)
    return


@app.cell
def taylor_controls(mo):
    taylor_task = mo.ui.dropdown(
        ["regression", "classification"], value="regression", label="loss"
    )
    taylor_lambda = mo.ui.slider(0, 40, step=1, value=0, label="λ", show_value=True)
    taylor_p0 = mo.ui.slider(
        0.05,
        0.95,
        step=0.05,
        value=0.5,
        label="previous probability p⁰ (classification)",
        show_value=True,
    )
    mo.hstack([taylor_task, taylor_lambda, taylor_p0], justify="start")
    return taylor_lambda, taylor_p0, taylor_task


@app.cell
def taylor_chart(
    COLORS, alt, grad_hess, mo, np, pd, sigmoid, taylor_lambda, taylor_p0, taylor_task
):
    _lam = taylor_lambda.value
    if taylor_task.value == "regression":
        _y = np.array([-10.0, 7.0, 8.0])
        _F0 = np.full(3, 0.5)
        _O = np.linspace(-6, 6, 241)
        _true = (
            np.array([0.5 * np.sum((_y - _F0 - o) ** 2) for o in _O])
            + 0.5 * _lam * _O**2
        )
    else:
        _y = np.array([0.0, 1.0, 1.0])
        _F0 = np.full(3, np.log(taylor_p0.value / (1 - taylor_p0.value)))
        _O = np.linspace(-6, 6, 241)
        _nll = lambda F: (
            -np.sum(_y * np.log(sigmoid(F)) + (1 - _y) * np.log(1 - sigmoid(F)))
        )
        _true = np.array([_nll(_F0 + o) for o in _O]) + 0.5 * _lam * _O**2
    _g, _h = grad_hess(_y, _F0, taylor_task.value)
    _base = _true[np.argmin(np.abs(_O))] - 0.0  # value at O = 0 (no penalty there)
    _approx = _base + _g.sum() * _O + 0.5 * (_h.sum() + _lam) * _O**2
    _Ostar = -_g.sum() / (_h.sum() + _lam)
    _Otrue = float(_O[np.argmin(_true)])
    _df = pd.concat(
        [
            pd.DataFrame({"O": _O, "objective": _true, "curve": "true loss + ½λO²"}),
            pd.DataFrame(
                {"O": _O, "objective": _approx, "curve": "2nd-order Taylor approx"}
            ),
        ]
    )
    _chart = (
        alt.Chart(_df)
        .mark_line(strokeWidth=3)
        .encode(
            x=alt.X("O:Q", title="output value O"),
            y=alt.Y("objective:Q", scale=alt.Scale(zero=False)),
            color=alt.Color(
                "curve:N",
                scale=alt.Scale(range=[COLORS["data"], COLORS["pos"]]),
                title=None,
            ),
            strokeDash=alt.StrokeDash(
                "curve:N", scale=alt.Scale(range=[[1, 0], [6, 4]]), legend=None
            ),
        )
        + alt.Chart(pd.DataFrame({"O": [_Ostar]}))
        .mark_rule(color=COLORS["pred"], strokeWidth=2)
        .encode(x="O:Q")
    ).properties(width="container", height=280, title="Red line = O* = −Σg / (Σh + λ)")
    mo.vstack(
        [
            _chart,
            mo.hstack(
                [
                    mo.stat(
                        f"{_Ostar:.3f}", label="O* from the formula", bordered=True
                    ),
                    mo.stat(
                        f"{_Otrue:.2f}",
                        label="minimum of the true curve (grid)",
                        bordered=True,
                    ),
                    mo.stat(
                        f"{_g.sum() ** 2 / (_h.sum() + _lam):.2f}",
                        label="similarity (Σg)²/(Σh+λ)",
                        bordered=True,
                    ),
                ],
                justify="start",
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.callout(
        mo.md("""
    **Try this**

    1. Regression, λ = 0: the video's data has loss **104.4** at O = 0 and **102.4** at O = 1. For squared error the Taylor parabola **is** the true curve, and O* = mean residual = 1.17.
    2. Increase λ to 4, then 40: the minimum slides toward 0. This is the shrinkage you saw in the output values.
    3. Switch to classification and move p⁰ toward 0.05 or 0.95: the Taylor parabola fits only near O = 0, and O* starts to differ from the true minimum. One step is an approximation; boosting fixes the rest in the next trees.
    """),
        kind="info",
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5. Crazy cool optimizations (Part 4)

    The **greedy** algorithm tests every threshold of every feature. On big data that is too slow, so XGBoost has an **approximate greedy algorithm**:
    it tests only **quantiles** as thresholds (about 33 by default). With data spread over many computers, a **quantile sketch** merges the values into an approximate histogram.

    The quantiles are **weighted**: each one has the same **sum of weights**, not the same count. The weight is the Hessian, i.e. the cover:
    1 for regression (normal quantiles), $p(1-p)$ for classification.

    Why? Low-confidence predictions (p near 0.5) have large weights. Equal-count quantiles can put two of them in one bin, where their residuals cancel.
    Weighted quantiles give them **their own bins**: "smaller quantiles when we need them".

    **Drag the predicted probabilities** (top panel). The bottom panel shows the weights. <span style="color:#999">Gray dashed</span> = equal-count boundaries, <span style="color:#F18F01">orange</span> = weighted boundaries.
    """)
    return


@app.cell
def quantile_widget_class(anywidget, traitlets):
    class WeightedQuantiles(anywidget.AnyWidget):
        """Drag the predicted probabilities; see weights p(1-p) and equal-count vs weighted quantile boundaries."""

        _esm = r"""
    function render({ model, el }) {
      const W = 640, H = 330, PAD = 44, TOP1 = 20, H1 = 140, TOP2 = 200, H2 = 90;
      const NS = "http://www.w3.org/2000/svg";
      const bar = document.createElement("div"); el.appendChild(bar);
      const svg = document.createElementNS(NS, "svg");
      svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
      Object.assign(svg.style, { width: "100%", maxWidth: W + "px", userSelect: "none", touchAction: "none" });
      el.appendChild(svg);
      const mk = (tag, attrs) => { const e = document.createElementNS(NS, tag); for (const k in attrs) e.setAttribute(k, attrs[k]); svg.appendChild(e); return e; };
      const toSvg = (evt) => { const p = svg.createSVGPoint(); p.x = evt.clientX; p.y = evt.clientY; return p.matrixTransform(svg.getScreenCTM().inverse()); };
      const lab = document.createElement("span"); lab.style.margin = "0 8px";
      const btn = (t, d) => { const b = document.createElement("button"); b.textContent = t;
        b.onclick = () => { model.set("nq", Math.max(1, Math.min(model.get("probs").length, model.get("nq") + d))); model.save_changes(); }; return b; };
      bar.append(btn("−", -1), lab, btn("+", 1));
      let drag = -1;
      const n = () => model.get("probs").length;
      const px = i => PAD + (i + 0.5) * (W - 2 * PAD) / n();
      const py = p => TOP1 + (1 - p) * H1;
      function boundaries(w, q) {
        const cum = []; let s = 0; w.forEach(v => { s += v; cum.push(s); });
        const out = new Set();
        for (let k = 1; k < q; k++) {
          const t = k * s / q; let best = 0;
          for (let j = 0; j < w.length - 1; j++) if (Math.abs(cum[j] - t) < Math.abs(cum[best] - t)) best = j;
          out.add(best);
        }
        return [...out];
      }
      function draw() {
        const ps = model.get("probs"), q = model.get("nq"), w = ps.map(p => p * (1 - p));
        lab.textContent = `${q} quantiles`;
        svg.innerHTML = "";
        mk("text", { x: 4, y: TOP1 - 6, "font-size": 11, fill: "currentColor" }).textContent = "predicted probability (drag)";
        mk("text", { x: 4, y: TOP2 - 6, "font-size": 11, fill: "currentColor" }).textContent = "weight = p(1 − p)";
        [0, 0.5, 1].forEach(v => { mk("line", { x1: PAD, x2: W - PAD, y1: py(v), y2: py(v), stroke: "rgba(128,128,128,0.25)" });
          mk("text", { x: PAD - 6, y: py(v) + 4, "text-anchor": "end", "font-size": 11, fill: "currentColor" }).textContent = v; });
        const step = (W - 2 * PAD) / n();
        const eq = []; for (let k = 1; k < q; k++) eq.push(Math.round(k * n() / q) - 1);
        eq.forEach(j => mk("line", { x1: PAD + (j + 1) * step, x2: PAD + (j + 1) * step, y1: TOP1, y2: TOP2 + H2, stroke: "#999", "stroke-width": 2, "stroke-dasharray": "5,4" }));
        const wb = boundaries(w, q);
        wb.forEach(j => mk("line", { x1: PAD + (j + 1) * step + 3, x2: PAD + (j + 1) * step + 3, y1: TOP1, y2: TOP2 + H2, stroke: "#F18F01", "stroke-width": 3 }));
        let start = 0; const sums = [];
        [...wb.sort((a, b) => a - b), n() - 1].forEach(j => { let s = 0; for (let k = start; k <= j; k++) s += w[k]; sums.push([start, j, s]); start = j + 1; });
        sums.forEach(([a, b, s]) => mk("text", { x: (px(a) + px(b)) / 2, y: H - 4, "text-anchor": "middle", "font-size": 12, fill: "#F18F01" }).textContent = `Σw = ${s.toFixed(2)}`);
        ps.forEach((p, i) => {
          const h = w[i] / 0.25 * H2;
          mk("rect", { x: px(i) - 16, y: TOP2 + H2 - h, width: 32, height: h, fill: "#6c5b7b", opacity: 0.7 });
          mk("text", { x: px(i), y: TOP2 + H2 - h - 4, "text-anchor": "middle", "font-size": 11, fill: "currentColor" }).textContent = w[i].toFixed(2);
          const c = mk("circle", { cx: px(i), cy: py(p), r: 10, fill: p >= 0.5 ? "#F18F01" : "#2E86AB", stroke: "#fff", "stroke-width": 2 });
          c.style.cursor = "ns-resize";
          c.addEventListener("pointerdown", e => { drag = i; svg.setPointerCapture(e.pointerId); });
          mk("text", { x: px(i) + 14, y: py(p) + 4, "font-size": 11, fill: "currentColor" }).textContent = p.toFixed(2);
        });
      }
      svg.addEventListener("pointermove", e => {
        if (drag < 0) return;
        const a = [...model.get("probs")];
        a[drag] = Math.max(0.01, Math.min(0.99, Math.round((1 - (toSvg(e).y - TOP1) / H1) * 100) / 100));
        model.set("probs", a); draw();
      });
      const stop = () => { if (drag >= 0) { drag = -1; model.save_changes(); } };
      svg.addEventListener("pointerup", stop); svg.addEventListener("pointerleave", stop);
      model.on("change:probs", draw); model.on("change:nq", draw); draw();
    }
    export default { render };
    """
        probs = traitlets.List(traitlets.Float()).tag(sync=True)
        nq = traitlets.Int(4).tag(sync=True)

    return (WeightedQuantiles,)


@app.cell
def quantiles(WeightedQuantiles, mo):
    quantiles = mo.ui.anywidget(
        WeightedQuantiles(probs=[0.1, 0.1, 0.9, 0.9, 0.6, 0.4], nq=4)
    )
    quantiles
    return (quantiles,)


@app.cell
def quantile_readout(mo, np, quantiles):
    def weighted_bins(w, q):
        """Same rule as the widget: boundary after the row whose cumulative weight is closest to k * total / q."""
        _cum = np.cumsum(w)
        _cuts = sorted(
            {int(np.argmin(np.abs(_cum[:-1] - k * _cum[-1] / q))) for k in range(1, q)}
        )
        return np.split(np.asarray(w), [c + 1 for c in _cuts])

    _p = np.array(quantiles.value["probs"])
    _w = _p * (1 - _p)
    _bins = weighted_bins(_w, quantiles.value["nq"])
    mo.md(
        "Weighted bins (Python check): "
        + " | ".join(f"**{b.sum():.2f}**" for b in _bins)
        + f" · total weight {_w.sum():.2f}. The video's example gives **0.18 | 0.18 | 0.24 | 0.24**."
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Sparsity-aware split finding: where do missing values go?

    Some rows have **no dosage**. XGBoost sorts the rows that do have a value and tests the usual thresholds (here 7.5, 15.5 and 23).
    For each threshold it computes the gain **twice**: once with all missing rows on the left (**Gain_left**), once with them on the right (**Gain_right**).
    The winning direction becomes the **default path** for missing values in all future predictions.

    Change the residuals of the two rows with missing dosage:
    """)
    return


@app.cell
def sparse_controls(mo):
    sparse_m1 = mo.ui.slider(
        -6, 6, step=0.5, value=-3, label="residual of missing row 1", show_value=True
    )
    sparse_m2 = mo.ui.slider(
        -6, 6, step=0.5, value=-2, label="residual of missing row 2", show_value=True
    )
    mo.hstack([sparse_m1, sparse_m2], justify="start")
    return sparse_m1, sparse_m2


@app.cell
def sparse_chart(COLORS, alt, mo, np, pd, sparse_m1, sparse_m2):
    _x = np.array([5.0, 10.0, 21.0, 25.0])
    _r = np.array([-3.5, -2.5, 3.5, 4.5])
    _m = np.array([sparse_m1.value, sparse_m2.value])

    def _sim(v):
        return v.sum() ** 2 / len(v) if len(v) else 0.0

    _root = _sim(np.concatenate([_r, _m]))
    _rows = []
    for _thr in (7.5, 15.5, 23.0):
        _l, _rr = _r[_x < _thr], _r[_x >= _thr]
        _rows.append(
            {
                "threshold": f"dosage < {_thr:g}",
                "missing go": "left",
                "gain": _sim(np.concatenate([_l, _m])) + _sim(_rr) - _root,
            }
        )
        _rows.append(
            {
                "threshold": f"dosage < {_thr:g}",
                "missing go": "right",
                "gain": _sim(_l) + _sim(np.concatenate([_rr, _m])) - _root,
            }
        )
    _df = pd.DataFrame(_rows)
    _best = _df.loc[_df["gain"].idxmax()]
    _chart = (
        alt.Chart(_df)
        .mark_bar()
        .encode(
            x=alt.X("threshold:N", title=None),
            xOffset="missing go:N",
            y=alt.Y("gain:Q", title="Gain"),
            color=alt.Color(
                "missing go:N",
                scale=alt.Scale(
                    domain=["left", "right"], range=[COLORS["neg"], COLORS["pos"]]
                ),
            ),
            tooltip=["threshold", "missing go", alt.Tooltip("gain:Q", format=".2f")],
        )
        .properties(width="container", height=220)
    )
    _tbl = pd.DataFrame(
        {
            "dosage": ["5", "10", "21", "25", "missing", "missing"],
            "residual": list(_r) + list(_m),
        }
    )
    mo.vstack(
        [
            mo.hstack([mo.ui.table(_tbl, selection=None), _chart], widths=[1, 2]),
            mo.md(
                f"Best: **{_best['threshold']}**, missing values go **{_best['missing go']}** by default (gain {_best['gain']:.2f})."
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The other optimizations in Part 4 are about hardware, not math:

    - **Cache-aware access:** gradients and Hessians are kept in the CPU cache, so similarity scores and outputs are computed fast.
    - **Blocks for out-of-core computation:** data that does not fit in memory is compressed on disk (the CPU decompresses faster than the disk reads).
      **Sharding** spreads the rows over many drives that read in parallel.
    - **Random subsets** of rows per tree (`subsample`) and of columns (`colsample_bytree`) make each tree faster to build.

    ## 6. The real library (XGBoost in Python, start to finish)

    First a check that the hand-built trees above are the real thing. The real `xgboost` on the Part 1 data with
    `base_score=0.5, max_depth=2, learning_rate=0.3, reg_lambda=0, min_child_weight=0` and one tree:
    """)
    return


@app.cell
def xgb_check(boost, mo, np, pd):
    import xgboost as xgb

    _x = np.array([10.0, 20.0, 25.0, 35.0])
    _y = np.array([-10.0, 7.0, 8.0, -7.0])
    _m = xgb.XGBRegressor(
        n_estimators=1,
        max_depth=2,
        learning_rate=0.3,
        reg_lambda=0,
        gamma=0,
        base_score=0.5,
        tree_method="exact",
        min_child_weight=0,
    ).fit(_x[:, None], _y)
    _ours = boost(_x, _y, "regression", 1, 0.3, 0.0, 0.0, 2)["F"][-1]
    _df = pd.DataFrame(
        {"dosage": _x, "xgboost": _m.predict(_x[:, None]), "this notebook": _ours}
    )
    mo.vstack(
        [
            mo.ui.table(_df.round(3), selection=None),
            mo.md(
                f"Same predictions: **{np.allclose(_df['xgboost'], _df['this notebook'], atol=1e-5)}**. "
                "Gains in the real tree: "
                + ", ".join(
                    f"{g:.2f}"
                    for g in _m.get_booster()
                    .trees_to_dataframe()
                    .query("Feature != 'Leaf'")["Gain"]
                )
            ),
        ]
    )
    return (xgb,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Customer churn

    The video uses IBM's **Telco customer churn** data: will a customer leave? Steps from the video:

    1. Drop the ID column (in the video also the exit-interview columns, which leak the answer).
    2. `TotalCharges` has **11 blank values**, all for new customers (tenure 0). Set them to 0 and convert to a number.
    3. **One-hot encode** the categories with `pd.get_dummies`. A missing category becomes a row of zeros, and the gain decides where it goes.
    4. Only about **27%** of customers left, so split with `stratify=y`.
    5. Train with **early stopping** (stop when 10 more trees do not improve `aucpr` on the test set).

    The video's first model found only about half of the leaving customers. Its grid search ended at
    `gamma=0.25, learning_rate=0.1, max_depth=4, reg_lambda=10, scale_pos_weight=3`. `scale_pos_weight` gives more weight to the rare class.
    """)
    return


@app.cell
def churn_data(np, pd):
    from sklearn.model_selection import train_test_split

    churn_raw = pd.read_csv(
        "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"
    )
    _df = churn_raw.drop(columns=["customerID"])
    _df["TotalCharges"] = pd.to_numeric(_df["TotalCharges"].replace(" ", "0"))
    churn_y = (_df.pop("Churn") == "Yes").astype(int)
    churn_X = pd.get_dummies(_df, dtype=np.uint8)
    churn_X_train, churn_X_test, churn_y_train, churn_y_test = train_test_split(
        churn_X, churn_y, random_state=42, stratify=churn_y
    )
    churn_blank = int((churn_raw["TotalCharges"] == " ").sum())
    return (
        churn_X,
        churn_X_test,
        churn_X_train,
        churn_blank,
        churn_y,
        churn_y_test,
        churn_y_train,
    )


@app.cell
def churn_controls(churn_X, churn_blank, churn_y, mo):
    churn_params = mo.ui.dictionary(
        {
            "max_depth": mo.ui.slider(
                1, 8, value=6, label="max_depth", show_value=True
            ),
            "learning_rate": mo.ui.slider(
                0.01,
                1,
                step=0.01,
                value=0.3,
                label="learning_rate (η)",
                show_value=True,
            ),
            "gamma": mo.ui.slider(
                0, 10, step=0.25, value=0, label="gamma (γ)", show_value=True
            ),
            "reg_lambda": mo.ui.slider(
                0, 20, step=0.5, value=1, label="reg_lambda (λ)", show_value=True
            ),
            "scale_pos_weight": mo.ui.slider(
                1, 6, step=0.5, value=1, label="scale_pos_weight", show_value=True
            ),
        }
    )
    mo.vstack(
        [
            mo.md(
                f"{len(churn_X):,} customers · {churn_X.shape[1]} columns after one-hot encoding · {churn_blank} blank `TotalCharges` · "
                f"{churn_y.mean():.0%} left. Start with the defaults, then try the video's tuned values."
            ),
            churn_params,
        ]
    )
    return (churn_params,)


@app.cell
def churn_model(
    COLORS,
    alt,
    churn_X_test,
    churn_X_train,
    churn_params,
    churn_y_test,
    churn_y_train,
    mo,
    pd,
    xgb,
):
    churn_clf = xgb.XGBClassifier(
        objective="binary:logistic",
        n_estimators=1000,
        early_stopping_rounds=10,
        eval_metric="aucpr",
        random_state=42,
        **churn_params.value,
    )
    churn_clf.fit(
        churn_X_train,
        churn_y_train,
        eval_set=[(churn_X_test, churn_y_test)],
        verbose=False,
    )
    _pred = churn_clf.predict(churn_X_test)
    _cm = pd.crosstab(
        pd.Series(churn_y_test.values, name="actual"),
        pd.Series(_pred, name="predicted"),
    )
    _rows = []
    for _a, _an in ((0, "stayed"), (1, "left")):
        for _p, _pn in ((0, "stayed"), (1, "left")):
            _n = int(_cm.loc[_a, _p]) if _p in _cm.columns else 0
            _rows.append(
                {
                    "actual": _an,
                    "predicted": _pn,
                    "n": _n,
                    "share": _n / int(_cm.loc[_a].sum()),
                    "correct": _a == _p,
                }
            )
    _df = pd.DataFrame(_rows)
    _df["label"] = _df.apply(lambda r: f"{r.n} ({r.share:.0%})", axis=1)
    _base = alt.Chart(_df).encode(
        x=alt.X("predicted:N", sort=["stayed", "left"]),
        y=alt.Y("actual:N", sort=["stayed", "left"]),
    )
    _heat = (
        _base.mark_rect().encode(
            color=alt.Color("share:Q", scale=alt.Scale(scheme="oranges"), legend=None)
        )
        + _base.mark_text(fontSize=16).encode(text="label:N")
    ).properties(width=300, height=200, title="Confusion matrix (test set)")
    _recall_left = float(
        _df.query("actual == 'left' and predicted == 'left'")["share"].iloc[0]
    )
    _recall_stay = float(
        _df.query("actual == 'stayed' and predicted == 'stayed'")["share"].iloc[0]
    )
    mo.hstack(
        [
            _heat,
            mo.vstack(
                [
                    mo.stat(
                        f"{_recall_left:.0%}",
                        label="leaving customers found",
                        bordered=True,
                    ),
                    mo.stat(
                        f"{_recall_stay:.0%}",
                        label="staying customers correct",
                        bordered=True,
                    ),
                    mo.stat(
                        f"{churn_clf.best_iteration + 1}",
                        label="trees (early stopping)",
                        bordered=True,
                    ),
                ]
            ),
        ],
        justify="start",
    )
    return (churn_clf,)


@app.cell
def churn_first_tree(churn_clf, mo):
    _t = churn_clf.get_booster().trees_to_dataframe().query("Tree == 0")
    mo.vstack(
        [
            mo.md(
                "**The first tree** as XGBoost stores it. `Gain` and `Cover` are the quantities from sections 1–3; the video uses them to choose the ranges for γ and λ."
            ),
            mo.ui.table(
                _t[
                    ["ID", "Feature", "Split", "Yes", "No", "Missing", "Gain", "Cover"]
                ].round(3),
                selection=None,
                page_size=8,
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.callout(
        mo.md("""
    **Try this**

    1. Default parameters: most "left" customers are predicted as "stayed". Accuracy looks fine because 73% stay.
    2. Set **scale_pos_weight = 3**: the model finds far more leaving customers, at the cost of some staying customers. This is the trade the video makes.
    3. Set the video's values (`gamma 0.25, learning_rate 0.1, max_depth 4, reg_lambda 10, scale_pos_weight 3`) and compare.
    4. The `Missing` column in the tree table is the **default direction** from section 5.
    """),
        kind="info",
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ## 7. Quiz
    """)
    return


@app.cell
def quiz(mo):
    quiz_questions = {
        "q1": (
            "Which leaf has the higher similarity score (λ = 0)?",
            ["{6.5, 7.5}", "{6.5, −7.5}", "the same"],
            "{6.5, 7.5}",
        ),
        "q2": (
            "With γ = 0, can XGBoost still prune a branch?",
            ["no, never", "yes, if the gain is negative", "only with λ = 0"],
            "yes, if the gain is negative",
        ),
        "q3": (
            "What does a larger λ do to output values?",
            ["shrinks them toward 0", "makes them larger", "nothing"],
            "shrinks them toward 0",
        ),
        "q4": (
            "Classification, previous p = 0.5 for 3 rows: what is the cover?",
            ["3", "0.75", "1.5"],
            "0.75",
        ),
        "q5": (
            "In classification, the output values are in…",
            ["probability", "log(odds)", "residuals"],
            "log(odds)",
        ),
        "q6": (
            "Why are XGBoost quantiles weighted by p(1−p)?",
            [
                "to give low-confidence rows their own bins",
                "to make all bins the same size",
                "to speed up sorting",
            ],
            "to give low-confidence rows their own bins",
        ),
        "q7": (
            "Where does a row with a missing value go?",
            [
                "always left",
                "the default direction with the larger gain",
                "it is dropped",
            ],
            "the default direction with the larger gain",
        ),
        "q8": (
            "The general output-value formula is…",
            ["−Σg / (Σh + λ)", "Σg / n", "(Σg)² / (Σh + λ)"],
            "−Σg / (Σh + λ)",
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

    | idea | regression | classification | general (Part 3) |
    |---|---|---|---|
    | initial prediction | 0.5 | p = 0.5, log(odds) = 0 | any constant |
    | residual / gradient | $y - p$ | $y - p$ | $g = \partial L / \partial p$ |
    | cover (per row) | 1 | $p(1-p)$ | $h = \partial^2 L / \partial p^2$ |
    | similarity | $\frac{(\sum r)^2}{n + \lambda}$ | $\frac{(\sum r)^2}{\sum p(1-p) + \lambda}$ | $\frac{(\sum g)^2}{\sum h + \lambda}$ |
    | output value | $\frac{\sum r}{n + \lambda}$ | $\frac{\sum r}{\sum p(1-p) + \lambda}$ (log-odds) | $\frac{-\sum g}{\sum h + \lambda}$ |
    | new prediction | $p + \eta\,O$ | $\text{logodds} + \eta\,O$, then logistic | $F + \eta\,O$ |

    - **Gain** = left + right − root similarity. Pick the largest; prune bottom-up when gain − γ < 0.
    - **λ** shrinks similarities and outputs, most for small leaves. **γ** prunes. **min_child_weight** forbids leaves with small cover. **η** makes each step small.
    - **Part 4:** approximate greedy with weighted quantiles, quantile sketch, sparsity-aware default directions, cache-aware access, compressed and sharded blocks.
    - **In practice:** one-hot encode, keep missing values, stratify imbalanced data, use early stopping and `scale_pos_weight`.
    """)
    return


if __name__ == "__main__":
    app.run()
