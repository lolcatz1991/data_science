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

    return alt, anywidget, mo, np, pd, traitlets


@app.cell(hide_code=True)
def title(mo):
    mo.vstack(
        [
            mo.md("# Decision trees, grown and pruned by hand: an explorable lesson"),
            mo.Html(
                '<iframe width="560" height="315" src="https://www.youtube.com/embed/videoseries?list=PLblh5JKOoLUKAtDViTvRGFpphEc24M-QH" title="StatQuest decision trees playlist" frameborder="0" allowfullscreen></iframe>'
            ),
            mo.md("""Based on the **StatQuest decision trees playlist** by Josh Starmer: *Decision and Classification Trees*, *Feature Selection and Missing Data*,
    *Regression Trees*, *How to Prune Regression Trees* and *Classification Trees in Python from Start to Finish*.

    A decision tree asks a true/false question at every node (true goes **left**), and a **leaf** gives the answer.
    The whole craft is choosing the questions: **Gini impurity** for categories, the **sum of squared residuals** for numbers, and **pruning** so the tree does not memorize the training data.
    The trees in `gradient_boosting.py` and `xgboost_explained.py` (same folder) are built on these ideas.

    **Color language used throughout:** <span style="color:#3c9d5d">**green = yes / loves it**</span> ·
    <span style="color:#d1495b">**red = no**</span> ·
    <span style="color:#6c5b7b">**purple = data / thresholds**</span> ·
    <span style="color:#e4572e">**orange-red = prediction**</span> ·
    <span style="color:#999">**gray = pruned**</span>"""),
        ]
    )
    return


@app.cell
def tree_draw():
    def draw_tree(node, box_w=170, line_h=16):
        """Render a nested {"lines", "fill", "stroke", "dashed", "yes", "no"} tree as SVG."""
        _boxes, _edges, _slot = [], [], [0]
        GX, GY = 12, 46

        def _h(n):
            return 14 + line_h * len(n["lines"])

        def place(n, depth):
            if n.get("yes") is None:
                _cx = _slot[0] * (box_w + GX) + box_w / 2
                _slot[0] += 1
            else:
                _a, _b = place(n["yes"], depth + 1), place(n["no"], depth + 1)
                _cx = (_a + _b) / 2
                _edges.append((_cx, depth, _a, "true", n["yes"].get("dashed")))
                _edges.append((_cx, depth, _b, "false", n["no"].get("dashed")))
            _boxes.append((n, _cx, depth))
            return _cx

        place(node, 0)
        _bh = max(_h(b[0]) for b in _boxes)
        _depth = max(b[2] for b in _boxes) + 1
        W, H = max(_slot[0] * (box_w + GX), box_w + GX), _depth * (_bh + GY)
        _o = [
            f'<svg viewBox="0 0 {W} {H}" style="width:100%;max-width:{W}px;font:12px sans-serif">'
        ]
        for _px, _d, _cx, _lab, _dash in _edges:
            _y1, _y2 = _d * (_bh + GY) + _bh, (_d + 1) * (_bh + GY)
            _c = "#bbb" if _dash else "#777"
            _o.append(
                f'<line x1="{_px}" y1="{_y1}" x2="{_cx}" y2="{_y2}" stroke="{_c}" stroke-width="2" {"stroke-dasharray=4,3" if _dash else ""}/>'
            )
            _o.append(
                f'<text x="{(_px + _cx) / 2 + (-30 if _lab == "true" else 4)}" y="{(_y1 + _y2) / 2}" fill="{_c}">{_lab}</text>'
            )
        for n, _cx, _d in _boxes:
            _x0, _y0 = _cx - box_w / 2, _d * (_bh + GY)
            _o.append(
                f'<rect x="{_x0}" y="{_y0}" width="{box_w}" height="{_h(n)}" rx="8" fill="{n.get("fill", "rgba(128,128,128,0.08)")}" '
                f'stroke="{n.get("stroke", "#6c5b7b")}" stroke-width="2" {"stroke-dasharray=5,3" if n.get("dashed") else ""}/>'
            )
            for _k, _l in enumerate(n["lines"]):
                _o.append(
                    f'<text x="{_cx}" y="{_y0 + 18 + _k * line_h}" text-anchor="middle" fill="{"#aaa" if n.get("dashed") else "currentColor"}">{_l}</text>'
                )
        _o.append("</svg>")
        return "".join(_o)

    return (draw_tree,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. Classification trees and Gini impurity

    The video's data: does a person love the movie *Cool As Ice*, predicted from whether they love popcorn, love soda, and their age. Edit the table if you like.

    To choose the question at the **root node**, try every feature and measure how **impure** (mixed) the leaves become. The video uses **Gini impurity**:

    $$\text{Gini} = 1 - p(\text{yes})^2 - p(\text{no})^2$$

    A pure leaf has Gini 0; a 50/50 leaf has 0.5. The Gini of a split is the average of its leaves, **weighted by how many people are in each leaf**.
    For a numeric feature like age, sort the values and try the **midpoint** between every pair of neighbours as the threshold.
    """)
    return


@app.cell
def ice_table(mo, pd):
    ice_table = mo.ui.data_editor(
        pd.DataFrame(
            {
                "loves popcorn": [True, True, False, False, True, True, False],
                "loves soda": [True, False, True, True, True, False, False],
                "age": [7, 12, 18, 35, 38, 50, 83],
                "loves Cool As Ice": [False, False, True, True, True, False, False],
            }
        )
    )
    ice_table
    return (ice_table,)


@app.cell
def gini_tools(np):
    def gini(y):
        """Gini impurity of a 0/1 array."""
        if len(y) == 0:
            return 0.0
        _p = float(np.mean(y))
        return 1 - _p**2 - (1 - _p) ** 2

    def candidate_splits(df, target, idx):
        """Every candidate question at a node, with the weighted Gini of its two leaves."""
        _y = df[target].to_numpy()[idx]
        _out = []
        for _col in df.columns:
            if _col == target:
                continue
            _v = df[_col].to_numpy()[idx]
            if df[_col].dtype == bool:
                _tests = [(f"{_col}?", _v.astype(bool), None)]
            else:
                _u = np.unique(_v.astype(float))
                _tests = [
                    (f"{_col} &lt; {t:g}", _v.astype(float) < t, float(t))
                    for t in (_u[:-1] + _u[1:]) / 2
                ]
            for _name, _mask, _thr in _tests:
                if _mask.all() or (~_mask).all():
                    continue
                _w = _mask.mean() * gini(_y[_mask]) + (~_mask).mean() * gini(_y[~_mask])
                _out.append(
                    {
                        "feature": _col,
                        "question": _name,
                        "threshold": _thr,
                        "mask": _mask,
                        "gini": _w,
                    }
                )
        return _out

    def grow(df, target, idx=None, min_leaf=1, min_decrease=0.0, depth=0, max_depth=10):
        """Grow a Gini tree. Stops when pure, too small, or when no split lowers the impurity enough."""
        idx = np.arange(len(df)) if idx is None else idx
        _y = df[target].to_numpy()[idx].astype(int)
        node = {
            "idx": idx,
            "gini": gini(_y),
            "n": len(idx),
            "yes_share": float(_y.mean()) if len(idx) else 0.0,
        }
        if node["gini"] == 0 or depth >= max_depth:
            return node
        _cands = [
            c
            for c in candidate_splits(df, target, idx)
            if c["mask"].sum() >= min_leaf and (~c["mask"]).sum() >= min_leaf
        ]
        if not _cands:
            return node
        _best = min(_cands, key=lambda c: c["gini"])
        if node["gini"] - _best["gini"] < max(min_decrease, 1e-12):
            node["rejected"] = _best
            return node
        node["split"] = _best
        node["yes"] = grow(
            df, target, idx[_best["mask"]], min_leaf, min_decrease, depth + 1, max_depth
        )
        node["no"] = grow(
            df,
            target,
            idx[~_best["mask"]],
            min_leaf,
            min_decrease,
            depth + 1,
            max_depth,
        )
        return node

    def gini_view(node, label_yes="loves it", label_no="does not"):
        """Convert a grown tree to the draw_tree format."""
        _cls = label_yes if node["yes_share"] > 0.5 else label_no
        _lines = [f"n = {node['n']} · Gini = {node['gini']:.3f}"]
        if "split" in node:
            return {
                "lines": [
                    f"<tspan font-weight='bold'>{node['split']['question']}</tspan>"
                ]
                + _lines,
                "yes": gini_view(node["yes"], label_yes, label_no),
                "no": gini_view(node["no"], label_yes, label_no),
            }
        _fill = (
            "rgba(60,157,93,0.18)"
            if node["yes_share"] > 0.5
            else "rgba(209,73,91,0.18)"
        )
        return {
            "lines": _lines
            + [
                f"<tspan font-weight='bold'>{_cls} ({node['yes_share']:.0%} yes)</tspan>"
            ],
            "fill": _fill,
            "stroke": "#e4572e",
        }

    return candidate_splits, gini, gini_view, grow


@app.cell
def root_candidates(COLORS, alt, candidate_splits, ice_table, mo, pd):
    ice_df = pd.DataFrame(ice_table.value)
    _c = candidate_splits(ice_df, "loves Cool As Ice", ice_df.index.to_numpy())
    _df = pd.DataFrame(
        [
            {
                "question": c["question"].replace("&lt;", "<"),
                "feature": c["feature"],
                "weighted Gini": round(c["gini"], 3),
            }
            for c in _c
        ]
    )
    _best = _df["weighted Gini"].min()
    _chart = (
        alt.Chart(_df)
        .mark_bar()
        .encode(
            y=alt.Y("question:N", sort=None, title=None),
            x=alt.X("weighted Gini:Q", scale=alt.Scale(domain=[0, 0.5])),
            color=alt.condition(
                alt.datum["weighted Gini"] <= _best + 1e-9,
                alt.value(COLORS["pred"]),
                alt.value(COLORS["ghost"]),
            ),
            tooltip=["question", "weighted Gini"],
        )
        + alt.Chart(_df)
        .mark_text(align="left", dx=4)
        .encode(
            y=alt.Y("question:N", sort=None),
            x="weighted Gini:Q",
            text="weighted Gini:Q",
        )
    ).properties(
        width="container",
        height=24 * len(_df) + 20,
        title="Root node: weighted Gini of every candidate question (red = lowest = chosen)",
    )
    mo.ui.altair_chart(_chart)
    return (ice_df,)


@app.cell
def colors():
    COLORS = {
        "yes": "#3c9d5d",
        "no": "#d1495b",
        "data": "#6c5b7b",
        "pred": "#e4572e",
        "ghost": "#999999",
        "blue": "#2E86AB",
    }
    return (COLORS,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Drag the age threshold

    Each dot is a person, placed by age. The JS computes the Gini of both sides as you drag; the curve below the line shows the weighted Gini for every threshold.
    """)
    return


@app.cell
def gini_widget_class(anywidget, traitlets):
    class GiniThreshold(anywidget.AnyWidget):
        """Drag a threshold along a numeric axis; see the Gini of each side and the weighted Gini curve."""

        _esm = r"""
    function render({ model, el }) {
      const W = 680, H = 250, PAD = 40, Y0 = 70, TOP2 = 120, H2 = 100;
      const NS = "http://www.w3.org/2000/svg";
      const svg = document.createElementNS(NS, "svg");
      svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
      Object.assign(svg.style, { width: "100%", maxWidth: W + "px", userSelect: "none", touchAction: "none" });
      el.appendChild(svg);
      const mk = (tag, attrs) => { const e = document.createElementNS(NS, tag); for (const k in attrs) e.setAttribute(k, attrs[k]); svg.appendChild(e); return e; };
      const toSvg = (evt) => { const p = svg.createSVGPoint(); p.x = evt.clientX; p.y = evt.clientY; return p.matrixTransform(svg.getScreenCTM().inverse()); };
      const lo = () => model.get("xmin"), hi = () => model.get("xmax");
      const sx = v => PAD + (v - lo()) / (hi() - lo()) * (W - 2 * PAD), ix = p => lo() + (p - PAD) / (W - 2 * PAD) * (hi() - lo());
      const gini = a => { if (!a.length) return 0; const p = a.reduce((s, v) => s + v, 0) / a.length; return 1 - p * p - (1 - p) * (1 - p); };
      const wg = t => { const xs = model.get("xs"), ys = model.get("ys"), L = [], R = [];
        xs.forEach((x, i) => (x < t ? L : R).push(ys[i])); const n = xs.length;
        return { L, R, g: L.length / n * gini(L) + R.length / n * gini(R) }; };
      let drag = false;
      function draw() {
        const xs = model.get("xs"), ys = model.get("ys"), t = model.get("threshold");
        svg.innerHTML = "";
        mk("line", { x1: PAD, x2: W - PAD, y1: Y0, y2: Y0, stroke: "#888", "stroke-width": 2 });
        for (let v = Math.ceil(lo() / 10) * 10; v <= hi(); v += 10) mk("text", { x: sx(v), y: Y0 + 18, "text-anchor": "middle", "font-size": 11, fill: "currentColor" }).textContent = v;
        xs.forEach((x, i) => mk("circle", { cx: sx(x), cy: Y0 - 14, r: 8, fill: ys[i] ? "#3c9d5d" : "#d1495b", stroke: "#fff", "stroke-width": 2 }));
        const { L, R, g } = wg(t);
        mk("text", { x: sx(t) - 8, y: 16, "text-anchor": "end", "font-size": 12, fill: "currentColor" }).textContent = `true (< ${t.toFixed(1)}): ${L.length} people, Gini ${gini(L).toFixed(3)}`;
        mk("text", { x: sx(t) + 8, y: 16, "font-size": 12, fill: "currentColor" }).textContent = `false: ${R.length} people, Gini ${gini(R).toFixed(3)}`;
        const s = [...new Set(xs)].sort((a, b) => a - b), mids = s.slice(1).map((v, k) => (v + s[k]) / 2);
        const sy = v => TOP2 + H2 - v / 0.5 * H2;
        mk("line", { x1: PAD, x2: W - PAD, y1: sy(0), y2: sy(0), stroke: "rgba(128,128,128,0.3)" });
        mk("text", { x: PAD - 4, y: sy(0.5) + 4, "text-anchor": "end", "font-size": 10, fill: "currentColor" }).textContent = "0.5";
        mk("text", { x: PAD - 4, y: sy(0) + 4, "text-anchor": "end", "font-size": 10, fill: "currentColor" }).textContent = "0";
        mids.forEach(m => { const v = wg(m).g; mk("circle", { cx: sx(m), cy: sy(v), r: 4, fill: "#6c5b7b" });
          mk("text", { x: sx(m), y: sy(v) - 8, "text-anchor": "middle", "font-size": 10, fill: "currentColor" }).textContent = v.toFixed(3); });
        mk("text", { x: W - PAD, y: TOP2 + H2 + 20, "text-anchor": "end", "font-size": 12, fill: "#e4572e" }).textContent = `weighted Gini at your threshold: ${g.toFixed(3)}`;
        mk("line", { x1: sx(t), x2: sx(t), y1: 24, y2: TOP2 + H2, stroke: "#e4572e", "stroke-width": 3 });
        const h = mk("rect", { x: sx(t) - 9, y: Y0 - 40, width: 18, height: 52, rx: 5, fill: "#e4572e", opacity: 0.85 });
        h.style.cursor = "ew-resize";
        h.addEventListener("pointerdown", e => { drag = true; svg.setPointerCapture(e.pointerId); });
      }
      svg.addEventListener("pointermove", e => { if (!drag) return; model.set("threshold", Math.round(Math.max(lo(), Math.min(hi(), ix(toSvg(e).x))) * 2) / 2); draw(); });
      const stop = () => { if (drag) { drag = false; model.save_changes(); } };
      svg.addEventListener("pointerup", stop); svg.addEventListener("pointerleave", stop);
      model.on("change:xs", draw); model.on("change:ys", draw); draw();
    }
    export default { render };
    """
        xs = traitlets.List(traitlets.Float()).tag(sync=True)
        ys = traitlets.List(traitlets.Int()).tag(sync=True)
        threshold = traitlets.Float(30.0).tag(sync=True)
        xmin = traitlets.Float(0.0).tag(sync=True)
        xmax = traitlets.Float(90.0).tag(sync=True)

    return (GiniThreshold,)


@app.cell
def age_drag(GiniThreshold, ice_df, mo):
    age_drag = mo.ui.anywidget(
        GiniThreshold(
            xs=ice_df["age"].astype(float).tolist(),
            ys=ice_df["loves Cool As Ice"].astype(bool).astype(int).tolist(),
            threshold=30.0,
            xmax=float(max(90, ice_df["age"].max() + 5)),
        )
    )
    age_drag
    return


@app.cell(hide_code=True)
def _(mo):
    mo.callout(
        mo.md("""
    **Try this**

    1. Check the video's numbers in the bar chart: *loves popcorn* **0.405**, *loves soda* **0.214**, *age < 9.5* **0.429**, *age < 15* and *age < 44* tie at **0.343**. Soda wins, so it is the root.
    2. Drag the age threshold between two dots: the Gini only changes when the threshold passes a person. That is why only the midpoints are tried.
    3. Change one person's answer in the table and watch the root question change.
    """),
        kind="info",
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Grow the whole tree

    After the root, the same search runs again **inside each node, using only that node's people**. In the soda lovers, *age < 12.5* gives Gini 0 and wins over popcorn (0.25).
    A leaf predicts its **majority class**.

    A tree that grows until every leaf is pure can end up with leaves of **one person**: it memorizes the data (**overfitting**).
    Two remedies from the videos: require a **minimum number of people per leaf**, or require each split to lower the impurity by at least some amount.
    The second one is also **automatic feature selection**: a feature that never lowers the impurity enough is never used.
    """)
    return


@app.cell
def grow_controls(mo):
    min_leaf = mo.ui.slider(
        1, 4, step=1, value=1, label="minimum people per leaf", show_value=True
    )
    min_dec = mo.ui.slider(
        0,
        0.3,
        step=0.01,
        value=0,
        label="minimum impurity decrease per split",
        show_value=True,
    )
    mo.hstack([min_leaf, min_dec], justify="start")
    return min_dec, min_leaf


@app.cell
def ice_tree(draw_tree, gini_view, grow, ice_df, min_dec, min_leaf, mo):
    ice_root = grow(
        ice_df, "loves Cool As Ice", min_leaf=min_leaf.value, min_decrease=min_dec.value
    )

    def _used(n):
        return (
            ({n["split"]["feature"]} | _used(n["yes"]) | _used(n["no"]))
            if "split" in n
            else set()
        )

    _all = [c for c in ice_df.columns if c != "loves Cool As Ice"]
    _unused = [c for c in _all if c not in _used(ice_root)]
    mo.vstack(
        [
            mo.Html(draw_tree(gini_view(ice_root))),
            mo.md(
                f"Features used: **{', '.join(sorted(_used(ice_root))) or 'none'}** · never used (automatically left out): **{', '.join(_unused) or 'none'}**"
            ),
        ]
    )
    return (ice_root,)


@app.cell
def predict_controls(mo):
    new_pop = mo.ui.checkbox(value=False, label="loves popcorn")
    new_soda = mo.ui.checkbox(value=True, label="loves soda")
    new_age = mo.ui.slider(1, 90, value=15, label="age", show_value=True)
    mo.hstack([mo.md("**New person:**"), new_pop, new_soda, new_age], justify="start")
    return new_age, new_pop, new_soda


@app.cell
def predict_new(ice_root, mo, new_age, new_pop, new_soda):
    _person = {
        "loves popcorn": new_pop.value,
        "loves soda": new_soda.value,
        "age": float(new_age.value),
    }
    _node, _path = ice_root, []
    while "split" in _node:
        _s = _node["split"]
        _ans = (
            bool(_person[_s["feature"]])
            if _s["threshold"] is None
            else _person[_s["feature"]] < _s["threshold"]
        )
        _path.append(
            f"{_s['question'].replace('&lt;', '<')} → **{'true' if _ans else 'false'}**"
        )
        _node = _node["yes"] if _ans else _node["no"]
    _verdict = (
        "loves Cool As Ice" if _node["yes_share"] > 0.5 else "does not love Cool As Ice"
    )
    mo.md(
        " · ".join(
            _path
            + [
                f"prediction: **{_verdict}** ({_node['yes_share']:.0%} of this leaf love it)"
            ]
        )
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Missing data

    The heart disease tree in the second video needs a value for *blocked arteries*, but one patient has none. The video's options:

    - **categories:** use the most common value, or copy the value of a **highly correlated column** (blocked arteries matches chest pain in every other patient, so copy chest pain).
    - **numbers:** use the mean or the median, or predict the value from a correlated column with **linear regression** (weight from height).

    Try the numeric case: one patient's weight is missing. Pick a strategy and compare the filled value with the hidden truth.
    """)
    return


@app.cell
def missing_controls(mo):
    miss_strategy = mo.ui.radio(
        options=["mean", "median", "regression on height"],
        value="regression on height",
        label="fill strategy",
        inline=True,
    )
    miss_height = mo.ui.slider(
        1.5,
        2.0,
        step=0.01,
        value=1.92,
        label="height of the patient with the missing weight (m)",
        show_value=True,
    )
    mo.hstack([miss_strategy, miss_height], justify="start")
    return miss_height, miss_strategy


@app.cell
def missing_demo(COLORS, alt, miss_height, miss_strategy, mo, np, pd):
    _rng = np.random.default_rng(5)
    _h = np.round(_rng.uniform(1.55, 1.95, 25), 2)
    _w = np.round(110 * _h - 115 + _rng.normal(0, 4, 25), 1)
    _truth = float(110 * miss_height.value - 115)
    _slope, _icpt = np.polyfit(_h, _w, 1)
    _fill = {
        "mean": float(_w.mean()),
        "median": float(np.median(_w)),
        "regression on height": float(_slope * miss_height.value + _icpt),
    }[miss_strategy.value]
    _df = pd.DataFrame({"height": _h, "weight": _w})
    _line = pd.DataFrame(
        {"height": [1.5, 2.0], "weight": [_slope * 1.5 + _icpt, _slope * 2.0 + _icpt]}
    )
    _chart = (
        alt.Chart(_df)
        .mark_circle(size=60, color=COLORS["data"])
        .encode(
            x=alt.X("height:Q", scale=alt.Scale(domain=[1.5, 2.0])),
            y=alt.Y("weight:Q", scale=alt.Scale(zero=False)),
        )
        + alt.Chart(_line)
        .mark_line(color=COLORS["ghost"], strokeDash=[5, 4])
        .encode(x="height:Q", y="weight:Q")
        + alt.Chart(pd.DataFrame({"height": [miss_height.value], "weight": [_fill]}))
        .mark_point(size=250, shape="diamond", filled=True, color=COLORS["pred"])
        .encode(x="height:Q", y="weight:Q")
        + alt.Chart(pd.DataFrame({"height": [miss_height.value], "weight": [_truth]}))
        .mark_point(size=200, color=COLORS["yes"], strokeWidth=3)
        .encode(x="height:Q", y="weight:Q")
    ).properties(
        width="container",
        height=240,
        title="Red diamond = filled value · green ring = hidden true weight",
    )
    mo.vstack(
        [
            _chart,
            mo.md(
                f"Filled: **{_fill:.1f} kg** · truth: **{_truth:.1f} kg** · error: **{abs(_fill - _truth):.1f} kg**"
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. Regression trees

    When the drug only works at **medium dosages**, a straight line fails: it predicts 45% at 20 mg where the drug really works 100%.
    A **regression tree** predicts a number in each leaf: the **average** of the training observations in that leaf.

    To choose a threshold, try the midpoint between every pair of neighbouring dosages, predict each side with its average, and add up the **squared residuals** (SSR).
    The threshold with the **lowest SSR** wins. **Drag the red threshold**; the curve below shows the SSR for every candidate.
    The data is reconstructed from the video (its numbers are close to the video's, not identical).
    """)
    return


@app.cell
def ssr_widget_class(anywidget, traitlets):
    class SSRThreshold(anywidget.AnyWidget):
        """Drag a threshold on a scatter plot; each side predicts its mean; see the SSR and the SSR curve."""

        _esm = r"""
    function render({ model, el }) {
      const W = 680, H = 400, PAD = 44, TOP = 20, H1 = 220, TOP2 = 280, H2 = 90;
      const NS = "http://www.w3.org/2000/svg";
      const svg = document.createElementNS(NS, "svg");
      svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
      Object.assign(svg.style, { width: "100%", maxWidth: W + "px", userSelect: "none", touchAction: "none" });
      el.appendChild(svg);
      const mk = (tag, attrs) => { const e = document.createElementNS(NS, tag); for (const k in attrs) e.setAttribute(k, attrs[k]); svg.appendChild(e); return e; };
      const toSvg = (evt) => { const p = svg.createSVGPoint(); p.x = evt.clientX; p.y = evt.clientY; return p.matrixTransform(svg.getScreenCTM().inverse()); };
      const XMAX = 40, sx = v => PAD + v / XMAX * (W - 2 * PAD), ix = p => (p - PAD) / (W - 2 * PAD) * XMAX, sy = v => TOP + H1 - v / 110 * H1;
      const mean = a => a.length ? a.reduce((s, v) => s + v, 0) / a.length : 0;
      const ssr = t => { const xs = model.get("xs"), ys = model.get("ys"), L = [], R = [];
        xs.forEach((x, i) => (x < t ? L : R).push(ys[i]));
        const mL = mean(L), mR = mean(R);
        return { mL, mR, s: L.reduce((s, v) => s + (v - mL) ** 2, 0) + R.reduce((s, v) => s + (v - mR) ** 2, 0) }; };
      let drag = false;
      function draw() {
        const xs = model.get("xs"), ys = model.get("ys"), t = model.get("threshold");
        svg.innerHTML = "";
        [0, 50, 100].forEach(v => { mk("line", { x1: PAD, x2: W - PAD, y1: sy(v), y2: sy(v), stroke: "rgba(128,128,128,0.2)" });
          mk("text", { x: PAD - 6, y: sy(v) + 4, "text-anchor": "end", "font-size": 11, fill: "currentColor" }).textContent = v + "%"; });
        for (let v = 0; v <= XMAX; v += 5) mk("text", { x: sx(v), y: TOP + H1 + 16, "text-anchor": "middle", "font-size": 11, fill: "currentColor" }).textContent = v;
        mk("text", { x: W / 2, y: TOP + H1 + 32, "text-anchor": "middle", "font-size": 12, fill: "currentColor" }).textContent = "drug dosage (mg) vs effectiveness";
        const { mL, mR, s } = ssr(t);
        xs.forEach((x, i) => { const m = x < t ? mL : mR;
          mk("line", { x1: sx(x), x2: sx(x), y1: sy(ys[i]), y2: sy(m), stroke: "#2E86AB", opacity: 0.5, "stroke-width": 2 });
          mk("circle", { cx: sx(x), cy: sy(ys[i]), r: 6, fill: "#6c5b7b" }); });
        mk("line", { x1: sx(0), x2: sx(t), y1: sy(mL), y2: sy(mL), stroke: "#e4572e", "stroke-width": 3 });
        mk("line", { x1: sx(t), x2: sx(XMAX), y1: sy(mR), y2: sy(mR), stroke: "#e4572e", "stroke-width": 3 });
        mk("line", { x1: sx(t), x2: sx(t), y1: TOP, y2: TOP2 + H2, stroke: "#e4572e", "stroke-width": 2, "stroke-dasharray": "5,4" });
        const h = mk("rect", { x: sx(t) - 9, y: TOP, width: 18, height: 30, rx: 5, fill: "#e4572e" }); h.style.cursor = "ew-resize";
        h.addEventListener("pointerdown", e => { drag = true; svg.setPointerCapture(e.pointerId); });
        mk("text", { x: W - PAD, y: TOP + 12, "text-anchor": "end", "font-size": 13, fill: "#e4572e" }).textContent = `dosage < ${t.toFixed(1)}: left mean ${mL.toFixed(1)}%, right mean ${mR.toFixed(1)}%, SSR ${s.toFixed(1)}`;
        const srt = [...new Set(xs)].sort((a, b) => a - b), mids = srt.slice(1).map((v, k) => (v + srt[k]) / 2), vals = mids.map(m => ssr(m).s);
        const vmax = Math.max(...vals), vmin = Math.min(...vals), sy2 = v => TOP2 + H2 - (v - 0) / vmax * H2;
        mk("text", { x: PAD, y: TOP2 - 6, "font-size": 11, fill: "currentColor" }).textContent = "SSR for every candidate threshold";
        mk("polyline", { points: mids.map((m, k) => `${sx(m)},${sy2(vals[k])}`).join(" "), fill: "none", stroke: "#6c5b7b", "stroke-width": 2 });
        mids.forEach((m, k) => mk("circle", { cx: sx(m), cy: sy2(vals[k]), r: vals[k] === vmin ? 6 : 3, fill: vals[k] === vmin ? "#e4572e" : "#6c5b7b" }));
      }
      svg.addEventListener("pointermove", e => { if (!drag) return; model.set("threshold", Math.round(Math.max(0.5, Math.min(39.5, ix(toSvg(e).x))) * 2) / 2); draw(); });
      const stop = () => { if (drag) { drag = false; model.save_changes(); } };
      svg.addEventListener("pointerup", stop); svg.addEventListener("pointerleave", stop);
      draw();
    }
    export default { render };
    """
        xs = traitlets.List(traitlets.Float()).tag(sync=True)
        ys = traitlets.List(traitlets.Float()).tag(sync=True)
        threshold = traitlets.Float(3.0).tag(sync=True)

    return (SSRThreshold,)


@app.cell
def dose_data(np):
    dose_x = np.array(
        [2, 4, 6, 8, 10, 13, 16, 18, 21, 23, 24, 25, 26, 27, 28, 30, 32, 35, 38], float
    )
    dose_y = np.array(
        [0, 0, 0, 0, 5, 20, 100, 100, 100, 100, 61, 55, 48, 47, 53, 0, 10, 0, 0], float
    )
    return dose_x, dose_y


@app.cell
def ssr_drag(SSRThreshold, dose_x, dose_y, mo):
    ssr_drag = mo.ui.anywidget(
        SSRThreshold(xs=dose_x.tolist(), ys=dose_y.tolist(), threshold=3.0)
    )
    ssr_drag
    return


@app.cell(hide_code=True)
def _(mo):
    mo.callout(
        mo.md("""
    **Try this**

    1. At **dosage < 3** the left side is one observation at 0% and the right side averages 38.8%: SSR ≈ 27,450 (the video: 27,468.5).
    2. Drag to **14.5**, the lowest point of the curve: that is the root of the video's tree.
    3. Notice how the blue residual sticks shrink when each side is more homogeneous.
    """),
        kind="info",
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### The full regression tree, and pruning it

    Repeat the search in each node. Without a limit, the tree puts every observation in its own leaf: no bias, but high variance.
    The video stops splitting when a node has fewer than **7 observations** (20 is common in practice), which gives four leaves.

    The fourth video **prunes** instead, with **cost complexity pruning** (also called weakest link pruning). Each subtree gets a **tree score**:

    $$\text{tree score} = \text{SSR} + \alpha\,T, \qquad T = \text{number of leaves}$$

    α is a penalty per leaf. With α = 0 the full tree always wins; as α grows, smaller trees win. The video picks α with **cross-validation**.
    """)
    return


@app.cell
def prune_controls(mo):
    min_split = mo.ui.slider(
        2,
        12,
        step=1,
        value=7,
        label="minimum observations to split a node",
        show_value=True,
    )
    alpha = mo.ui.slider(
        0, 30000, step=500, value=10000, label="α (penalty per leaf)", show_value=True
    )
    mo.hstack([min_split, alpha], justify="start")
    return alpha, min_split


@app.cell
def prune_view(COLORS, alpha, alt, dose_x, dose_y, draw_tree, min_split, mo, np, pd):
    from sklearn.tree import DecisionTreeRegressor

    _X = dose_x[:, None]
    _full = DecisionTreeRegressor(
        min_samples_split=min_split.value, random_state=0
    ).fit(_X, dose_y)
    _path = _full.cost_complexity_pruning_path(_X, dose_y)
    _N = len(dose_y)
    _rows = []
    for _a in np.unique(_path.ccp_alphas):
        _t = DecisionTreeRegressor(
            min_samples_split=min_split.value, ccp_alpha=_a, random_state=0
        ).fit(_X, dose_y)
        _ssr = float(((dose_y - _t.predict(_X)) ** 2).sum())
        _rows.append(
            {
                "leaves": int(_t.get_n_leaves()),
                "SSR": _ssr,
                "alpha_from": float(_a * _N),
                "tree": _t,
            }
        )
    _subs = pd.DataFrame(_rows).drop_duplicates("leaves")
    _subs["tree score"] = _subs["SSR"] + alpha.value * _subs["leaves"]
    _win = _subs.loc[_subs["tree score"].idxmin()]
    prune_best = _win["tree"]

    def _view(t, i=0):
        _tr = t.tree_
        _n, _v = int(_tr.n_node_samples[i]), float(_tr.value[i][0][0])
        if _tr.children_left[i] == -1:
            return {
                "lines": [
                    f"n = {_n}",
                    f"<tspan font-weight='bold' fill='#e4572e'>predict {_v:.1f}%</tspan>",
                ],
                "stroke": "#e4572e",
            }
        return {
            "lines": [
                f"<tspan font-weight='bold'>dosage &lt; {_tr.threshold[i]:g}</tspan>",
                f"n = {_n} · mean {_v:.1f}%",
            ],
            "yes": _view(t, _tr.children_left[i]),
            "no": _view(t, _tr.children_right[i]),
        }

    _score = (
        alt.Chart(_subs.drop(columns="tree"))
        .mark_bar()
        .encode(
            x=alt.X("leaves:O", title="leaves T"),
            y=alt.Y("tree score:Q"),
            color=alt.condition(
                alt.datum.leaves == int(_win["leaves"]),
                alt.value(COLORS["pred"]),
                alt.value(COLORS["ghost"]),
            ),
            tooltip=[
                "leaves",
                alt.Tooltip("SSR:Q", format=",.1f"),
                alt.Tooltip("tree score:Q", format=",.1f"),
            ],
        )
        .properties(
            width=260, height=220, title=f"Tree score = SSR + {alpha.value:,} × T"
        )
    )
    _g = np.linspace(0, 40, 401)
    _fit = pd.DataFrame({"dosage": _g, "prediction": prune_best.predict(_g[:, None])})
    _fitchart = (
        alt.Chart(pd.DataFrame({"dosage": dose_x, "effectiveness": dose_y}))
        .mark_circle(size=60, color=COLORS["data"])
        .encode(x="dosage:Q", y="effectiveness:Q")
        + alt.Chart(_fit)
        .mark_line(color=COLORS["pred"], strokeWidth=3, interpolate="step-after")
        .encode(x="dosage:Q", y="prediction:Q")
    ).properties(
        width=330, height=220, title=f"Chosen subtree: {int(_win['leaves'])} leaves"
    )
    _tbl = (
        _subs.drop(columns="tree")
        .rename(columns={"alpha_from": "wins from α ≈"})
        .round(1)
    )
    mo.vstack(
        [
            mo.hstack([_score, _fitchart], justify="start"),
            mo.Html(draw_tree(_view(prune_best), box_w=150)),
            mo.ui.table(_tbl, selection=None),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.callout(
        mo.md("""
    **Try this**

    1. With 7 observations per split, the full tree has **4 leaves**: dosage < 14.5, ≥ 29, and 23.5 to 29 vs 14.5 to 23.5, like the video.
    2. Move α from 0 up: with this data the winner goes 4 → 3 → 1 leaves (breakpoints in the column *wins from α ≈*).
       In the video's exact data, the 2-leaf tree also gets a turn: breakpoints 10,000, 15,000 and 22,000. Which subtrees ever win depends on the data.
    3. Set **minimum observations = 2**: the full tree memorizes the data, and α decides how much of it survives.
    """),
        kind="info",
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4. Classification trees in Python, start to finish

    The video's data: the UCI **Cleveland heart disease** set, downloaded here directly. The steps:

    1. The file has no header, so the column names come from the UCI site.
    2. `ca` and `thal` contain **'?'** for missing values. 6 of 303 rows have one; they are removed, leaving **297**.
    3. **One-hot encode** `cp`, `restecg`, `slope` and `thal`: as numbers, chest pain type 4 would look "closer" to 3 than to 1.
    4. The target `hd` runs from 0 to 4; everything above 0 becomes 1 (heart disease).
    5. `train_test_split(random_state=42)`: 222 training and 75 test patients.
    """)
    return


@app.cell
def heart(np, pd):
    from sklearn.model_selection import cross_val_score, train_test_split
    from sklearn.tree import DecisionTreeClassifier

    _cols = [
        "age",
        "sex",
        "cp",
        "restbp",
        "chol",
        "fbs",
        "restecg",
        "thalach",
        "exang",
        "oldpeak",
        "slope",
        "ca",
        "thal",
        "hd",
    ]
    heart_raw = pd.read_csv(
        "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data",
        header=None,
        names=_cols,
    )
    heart_missing = int((heart_raw == "?").any(axis=1).sum())
    _df = heart_raw[(heart_raw != "?").all(axis=1)].astype(float)
    heart_X = pd.get_dummies(
        _df.drop(columns="hd"), columns=["cp", "restecg", "slope", "thal"], dtype=float
    )
    heart_y = (_df["hd"] > 0).astype(int)
    h_Xtr, h_Xte, h_ytr, h_yte = train_test_split(heart_X, heart_y, random_state=42)
    heart_full = DecisionTreeClassifier(random_state=42).fit(h_Xtr, h_ytr)
    heart_alphas = heart_full.cost_complexity_pruning_path(h_Xtr, h_ytr).ccp_alphas[:-1]
    _rows = []
    for _a in heart_alphas:
        _t = DecisionTreeClassifier(random_state=42, ccp_alpha=_a).fit(h_Xtr, h_ytr)
        _cv = cross_val_score(
            DecisionTreeClassifier(random_state=42, ccp_alpha=_a), h_Xtr, h_ytr, cv=5
        )
        _rows.append(
            {
                "alpha": float(_a),
                "train": _t.score(h_Xtr, h_ytr),
                "test": _t.score(h_Xte, h_yte),
                "cv mean": _cv.mean(),
                "cv std": _cv.std(),
            }
        )
    heart_path = pd.DataFrame(_rows)
    heart_best_alpha = float(heart_path.loc[heart_path["cv mean"].idxmax(), "alpha"])
    return (
        DecisionTreeClassifier,
        h_Xte,
        h_Xtr,
        h_yte,
        h_ytr,
        heart_X,
        heart_alphas,
        heart_best_alpha,
        heart_full,
        heart_missing,
        heart_path,
        heart_raw,
    )


@app.cell
def confusion(alt, pd):
    def confusion_chart(y_true, y_pred, title):
        """Confusion matrix heatmap with counts and row percentages."""
        _names = ["no heart disease", "heart disease"]
        _ct = pd.crosstab(
            pd.Series(y_true, name="a"), pd.Series(y_pred, name="p")
        ).reindex(index=[0, 1], columns=[0, 1], fill_value=0)
        _df = pd.DataFrame(
            [
                {
                    "actual": _names[a],
                    "predicted": _names[p],
                    "n": int(_ct.loc[a, p]),
                    "share": _ct.loc[a, p] / _ct.loc[a].sum(),
                }
                for a in (0, 1)
                for p in (0, 1)
            ]
        )
        _df["label"] = [f"{r.n} ({r.share:.0%})" for r in _df.itertuples()]
        _b = alt.Chart(_df).encode(
            x=alt.X("predicted:N", sort=_names), y=alt.Y("actual:N", sort=_names)
        )
        return (
            _b.mark_rect().encode(
                color=alt.Color(
                    "share:Q", scale=alt.Scale(scheme="purples"), legend=None
                )
            )
            + _b.mark_text(fontSize=15).encode(text="label:N")
        ).properties(width=260, height=160, title=title)

    return (confusion_chart,)


@app.cell
def heart_prelim(
    confusion_chart, h_Xte, h_yte, heart_X, heart_full, heart_missing, heart_raw, mo
):
    mo.vstack(
        [
            mo.md(
                f"{len(heart_raw)} rows, **{heart_missing}** with '?' → {len(heart_X)} rows · {heart_X.shape[1]} columns after one-hot encoding. "
                f"The unpruned tree has **{heart_full.get_n_leaves()} leaves** and depth {heart_full.get_depth()}: it is overfit."
            ),
            confusion_chart(
                h_yte, heart_full.predict(h_Xte), "Preliminary tree (test set)"
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Cost complexity pruning with cross-validation

    `cost_complexity_pruning_path` lists every α where the best subtree changes (the largest α, which leaves only the root, is dropped).
    For classification the α values are small, because Gini runs from 0 to 1 while SSR can be huge.
    One train/test split can be misleading, so the video uses **5-fold cross-validation** on the training data for every α. Pick α with the slider:
    """)
    return


@app.cell
def alpha_pick(heart_alphas, heart_best_alpha, mo):
    _steps = [round(float(a), 5) for a in heart_alphas]
    alpha_pick = mo.ui.slider(
        steps=_steps,
        value=round(heart_best_alpha, 5),
        label="ccp_alpha",
        show_value=True,
    )
    alpha_pick
    return (alpha_pick,)


@app.cell
def heart_path_chart(COLORS, alpha_pick, alt, heart_best_alpha, heart_path, mo, pd):
    _long = heart_path.melt(
        "alpha",
        value_vars=["train", "test", "cv mean"],
        var_name="accuracy of",
        value_name="accuracy",
    )
    _band = heart_path.assign(
        lo=heart_path["cv mean"] - heart_path["cv std"],
        hi=heart_path["cv mean"] + heart_path["cv std"],
    )
    _chart = (
        alt.Chart(_band)
        .mark_area(opacity=0.15, color=COLORS["data"], interpolate="step-after")
        .encode(x="alpha:Q", y="lo:Q", y2="hi:Q")
        + alt.Chart(_long)
        .mark_line(point=True, interpolate="step-after")
        .encode(
            x=alt.X("alpha:Q", title="ccp_alpha"),
            y=alt.Y("accuracy:Q", scale=alt.Scale(domain=[0.5, 1])),
            color=alt.Color(
                "accuracy of:N",
                scale=alt.Scale(
                    domain=["train", "test", "cv mean"],
                    range=[COLORS["ghost"], COLORS["blue"], COLORS["data"]],
                ),
            ),
        )
        + alt.Chart(pd.DataFrame({"alpha": [alpha_pick.value]}))
        .mark_rule(color=COLORS["pred"], strokeWidth=2)
        .encode(x="alpha:Q")
    ).properties(
        width="container",
        height=260,
        title="Purple band = cross-validation mean ± 1 std",
    )
    mo.vstack(
        [
            _chart,
            mo.md(
                f"Best α by 5-fold cross-validation: **{heart_best_alpha:.4f}** (the video: about 0.014)."
            ),
        ]
    )
    return


@app.cell
def heart_final(
    DecisionTreeClassifier,
    alpha_pick,
    confusion_chart,
    draw_tree,
    h_Xte,
    h_Xtr,
    h_yte,
    h_ytr,
    heart_X,
    mo,
):
    heart_tree = DecisionTreeClassifier(
        random_state=42, ccp_alpha=alpha_pick.value
    ).fit(h_Xtr, h_ytr)

    def _view(t, i=0):
        _tr = t.tree_
        _val = _tr.value[i][0] * _tr.n_node_samples[i]
        _no, _yes = round(_val[0]), round(_val[1])
        _p = _yes / (_no + _yes)
        _fill = (
            f"rgba(46,134,171,{abs(_p - 0.5) * 1.2:.2f})"
            if _p > 0.5
            else f"rgba(241,143,1,{abs(_p - 0.5) * 1.2:.2f})"
        )
        _lines = [
            f"gini = {_tr.impurity[i]:.3f}",
            f"samples = {_tr.n_node_samples[i]}",
            f"value = [{_no}, {_yes}]",
            f"class = {'HD' if _p > 0.5 else 'no HD'}",
        ]
        if _tr.children_left[i] == -1:
            return {"lines": _lines, "fill": _fill, "stroke": "#e4572e"}
        return {
            "lines": [
                f"<tspan font-weight='bold'>{heart_X.columns[_tr.feature[i]]} ≤ {_tr.threshold[i]:.2f}</tspan>"
            ]
            + _lines,
            "fill": _fill,
            "yes": _view(t, _tr.children_left[i]),
            "no": _view(t, _tr.children_right[i]),
        }

    _svg = (
        draw_tree(_view(heart_tree), box_w=150, line_h=14)
        if heart_tree.get_n_leaves() <= 16
        else None
    )
    mo.vstack(
        [
            mo.hstack(
                [
                    confusion_chart(
                        h_yte,
                        heart_tree.predict(h_Xte),
                        f"Pruned tree, α = {alpha_pick.value} (test set)",
                    ),
                    mo.vstack(
                        [
                            mo.stat(
                                f"{heart_tree.get_n_leaves()}",
                                label="leaves",
                                bordered=True,
                            ),
                            mo.stat(
                                f"{heart_tree.score(h_Xte, h_yte):.0%}",
                                label="test accuracy",
                                bordered=True,
                            ),
                        ]
                    ),
                ],
                justify="start",
            ),
            mo.Html(_svg)
            if _svg
            else mo.md(
                f"_The tree has {heart_tree.get_n_leaves()} leaves; increase α to draw it._"
            ),
            mo.md(
                "Orange = mostly no heart disease, blue = mostly heart disease; darker = purer (lower Gini). `value = [no, yes]` counts the training patients in the node."
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.callout(
        mo.md("""
    **Try this**

    1. With the cross-validated α, the confusion matrix matches the video's pruned tree: **34 of 42** without and **28 of 33** with heart disease correct (preliminary tree: 31/42 and 26/33).
    2. Read the root: `ca ≤ 0.5` (number of major vessels colored by fluoroscopy). True goes left.
    3. Slide α to 0: the tree grows huge, training accuracy is 100%, and test accuracy drops. That is memorizing the answers instead of understanding the questions.
    """),
        kind="info",
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ## 5. Quiz
    """)
    return


@app.cell
def quiz(mo):
    quiz_questions = {
        "q1": (
            "Gini impurity of a leaf with 1 yes and 3 no?",
            ["0.25", "0.375", "0.5"],
            "0.375",
        ),
        "q2": (
            "Which numeric thresholds are tried?",
            [
                "every integer",
                "midpoints between sorted neighbouring values",
                "the mean only",
            ],
            "midpoints between sorted neighbouring values",
        ),
        "q3": (
            "A classification leaf predicts…",
            ["the majority class", "the Gini value", "a random class"],
            "the majority class",
        ),
        "q4": (
            "A regression leaf predicts…",
            ["the median", "the average of its observations", "the largest value"],
            "the average of its observations",
        ),
        "q5": (
            "A feature that never lowers the impurity…",
            [
                "is used at the root",
                "is never used: automatic feature selection",
                "causes an error",
            ],
            "is never used: automatic feature selection",
        ),
        "q6": ("Tree score = …", ["SSR + αT", "SSR × α", "Gini + T"], "SSR + αT"),
        "q7": (
            "A larger α gives…",
            ["bigger trees", "smaller trees", "the same tree"],
            "smaller trees",
        ),
        "q8": (
            "How is α chosen?",
            ["always 0", "cross-validation", "the largest value on the path"],
            "cross-validation",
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

    | | classification tree | regression tree |
    |---|---|---|
    | split quality | weighted Gini impurity $1 - p_\text{yes}^2 - p_\text{no}^2$ (or entropy) | sum of squared residuals |
    | numeric thresholds | midpoints of sorted neighbours | same |
    | leaf output | majority class | average of the observations |
    | stop growing | pure leaf, minimum leaf size, minimum impurity decrease | minimum observations to split (e.g. 7 or 20) |
    | prune | cost complexity: Gini-based score + αT | tree score = SSR + αT |
    | choose α | cross-validation | cross-validation |

    **Terms:** root node · internal nodes (branches) · leaves · impure · overfitting.
    **Missing data:** most common value or a correlated column (categories); mean, median or regression on a correlated column (numbers); or drop the rows, as in the Python video.
    """)
    return


if __name__ == "__main__":
    app.run()
