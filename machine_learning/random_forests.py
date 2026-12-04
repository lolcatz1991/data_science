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
    from sklearn.ensemble import RandomForestClassifier

    return RandomForestClassifier, alt, anywidget, mo, np, pd, traitlets


@app.cell(hide_code=True)
def title(mo):
    mo.vstack(
        [
            mo.md("# Random forests: many different trees, one vote"),
            mo.Html(
                '<iframe width="560" height="315" src="https://www.youtube.com/embed/videoseries?list=PLblh5JKOoLUIE96dI3U7oxHaCAbZgfhHk" title="StatQuest random forests playlist" frameborder="0" allowfullscreen></iframe>'
            ),
            mo.md("""Based on the **StatQuest random forests playlist** by Josh Starmer: *Part 1 Building, Using and Evaluating*, *Part 2 Missing Data and Clustering* and *Random Forests in R* (redone here in Python).

    Decision trees are easy to build and read, but they are **inaccurate on new data**. A random forest builds **hundreds of different trees** and lets them **vote**.
    The trees differ because each one sees a **bootstrapped dataset** and only a **random subset of variables** at each split.
    The forest also gives a free accuracy estimate (**out-of-bag error**), a way to **fill in missing data**, and a **similarity** between any two samples.
    Single trees are covered in `decision_trees.py` (same folder).

    **Color language used throughout:** <span style="color:#3c9d5d">**green = no heart disease / class 0**</span> ·
    <span style="color:#d1495b">**red = heart disease / class 1**</span> ·
    <span style="color:#6c5b7b">**purple = in the bootstrapped dataset**</span> ·
    <span style="color:#F18F01">**orange = out-of-bag**</span> ·
    <span style="color:#999">**gray = single tree / previous state**</span>"""),
        ]
    )
    return


@app.cell
def colors():
    COLORS = {
        "c0": "#3c9d5d",
        "c1": "#d1495b",
        "bag": "#6c5b7b",
        "oob": "#F18F01",
        "ghost": "#999999",
        "blue": "#2E86AB",
    }
    return (COLORS,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. Step 1: a bootstrapped dataset

    To make a bootstrapped dataset **of the same size** as the original, pick samples at random **with replacement**: the same sample can be picked more than once.
    The samples that are never picked form the **out-of-bag dataset** ("I would have named it the out-of-boot dataset").
    The video says that typically **about one third** of the data is out-of-bag. Draw some bootstraps and check:
    """)
    return


@app.cell
def bootstrap_widget_class(anywidget, traitlets):
    class BootstrapBag(anywidget.AnyWidget):
        """Animated bootstrap draws. Purple = picked (with counts), orange = out-of-bag."""

        _esm = r"""
    function render({ model, el }) {
      const ctl = document.createElement("div"); el.appendChild(ctl);
      const grid = document.createElement("div"); Object.assign(grid.style, { display: "flex", flexWrap: "wrap", gap: "4px", margin: "8px 0", maxWidth: "680px" });
      el.appendChild(grid);
      const info = document.createElement("div"); info.style.font = "14px sans-serif"; el.appendChild(info);
      let timer = null, counts = [], step = 0;
      const btn = (t, fn) => { const b = document.createElement("button"); b.textContent = t; b.style.marginRight = "6px"; b.onclick = fn; ctl.appendChild(b); return b; };
      function draw() {
        const n = model.get("n");
        grid.innerHTML = "";
        for (let i = 0; i < n; i++) {
          const c = counts[i] || 0, d = document.createElement("div");
          Object.assign(d.style, { width: n > 40 ? "26px" : "44px", height: n > 40 ? "26px" : "44px", borderRadius: "8px", display: "flex",
            alignItems: "center", justifyContent: "center", font: (n > 40 ? "10px" : "13px") + " sans-serif", color: "white",
            background: c > 0 ? "#6c5b7b" : (step >= n ? "#F18F01" : "rgba(128,128,128,0.35)"), opacity: c > 0 ? Math.min(1, 0.55 + 0.15 * c) : 1 });
          d.textContent = c > 1 ? `${i + 1}×${c}` : `${i + 1}`;
          grid.appendChild(d);
        }
        const oob = counts.filter((c, i) => i < n && !c).length + Math.max(0, n - counts.length);
        const h = model.get("history");
        const mean = h.length ? h.reduce((s, v) => s + v, 0) / h.length : 0;
        info.innerHTML = step >= n ? `this bootstrap: <b>${n - oob}</b> distinct samples picked, <b style="color:#F18F01">${oob} out-of-bag (${(100 * oob / n).toFixed(0)}%)</b> · ` +
          `average over ${h.length} bootstraps: <b>${(100 * mean).toFixed(1)}%</b> out-of-bag` : `drawing pick ${step} of ${n}…`;
      }
      function finish() {
        const n = model.get("n"), oob = Array.from({ length: n }, (_, i) => counts[i] || 0).filter(c => !c).length;
        model.set("history", [...model.get("history"), oob / n]); model.save_changes(); draw();
      }
      function one(animated) {
        clearInterval(timer); const n = model.get("n"); counts = new Array(n).fill(0); step = 0;
        if (!animated) { for (; step < n; step++) counts[Math.floor(Math.random() * n)]++; finish(); return; }
        timer = setInterval(() => { counts[Math.floor(Math.random() * n)]++; step++; draw(); if (step >= n) { clearInterval(timer); finish(); } }, Math.max(20, 1200 / n));
      }
      btn("draw one bootstrap", () => one(true));
      btn("draw 100 bootstraps", () => { for (let k = 0; k < 100; k++) one(false); });
      btn("reset", () => { clearInterval(timer); counts = []; step = 0; model.set("history", []); model.save_changes(); draw(); });
      const lab = document.createElement("span"); lab.textContent = " samples: "; ctl.appendChild(lab);
      const sel = document.createElement("select"); [4, 10, 30, 100].forEach(v => { const o = document.createElement("option"); o.value = v; o.textContent = v; sel.appendChild(o); });
      sel.value = model.get("n"); sel.onchange = () => { model.set("n", +sel.value); model.set("history", []); model.save_changes(); counts = []; step = 0; draw(); };
      ctl.appendChild(sel);
      draw();
      return () => clearInterval(timer);
    }
    export default { render };
    """
        n = traitlets.Int(10).tag(sync=True)
        history = traitlets.List(traitlets.Float()).tag(sync=True)

    return (BootstrapBag,)


@app.cell
def bag(BootstrapBag, mo):
    bag = mo.ui.anywidget(BootstrapBag(n=10))
    bag
    return (bag,)


@app.cell
def bag_readout(COLORS, alt, bag, mo, np, pd):
    _n, _h = bag.value["n"], bag.value["history"]
    _theory = (1 - 1 / _n) ** _n
    if _h:
        _df = pd.DataFrame({"out-of-bag share": _h})
        _chart = (
            alt.Chart(_df)
            .mark_bar(color=COLORS["oob"])
            .encode(
                x=alt.X(
                    "out-of-bag share:Q",
                    bin=alt.Bin(step=1 / _n if _n <= 30 else 0.02),
                    scale=alt.Scale(domain=[0, 1]),
                ),
                y="count()",
            )
            + alt.Chart(pd.DataFrame({"x": [_theory]}))
            .mark_rule(color=COLORS["bag"], strokeWidth=3)
            .encode(x="x:Q")
        ).properties(
            width="container",
            height=160,
            title="Out-of-bag share per bootstrap (purple line = theory)",
        )
    else:
        _chart = mo.md("_Draw some bootstraps._")
    mo.vstack(
        [
            _chart,
            mo.md(
                f"Theory: a sample is missed by all {_n} picks with probability $(1 - 1/{_n})^{{{_n}}} = {_theory:.3f}$, "
                f"which approaches $1/e \\approx {np.exp(-1):.3f}$ for big datasets: **about one third**."
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Steps 2 and 3: random variables per split, then repeat

    **Step 2:** build a decision tree from the bootstrapped data, but at **each split consider only a random subset of the variables** (in the video: 2 of 4).
    A variable can still be used more than once in the same tree, because every split chooses from the full list again.
    **Step 3:** go back to step 1 and repeat, ideally hundreds of times.

    The bootstraps and the random subsets give **a wide variety of trees**, and that variety is what makes the forest better than one tree.
    A new sample runs down **every tree** and the class with **the most votes wins**. Bootstrapping plus aggregating the votes is called **bagging**.

    Below: six trees from one forest (each saw a different bootstrap), and the forest's vote. Data: two noisy half-moons.
    """)
    return


@app.cell
def forest_controls(mo):
    fz_trees = mo.ui.slider(
        1, 300, step=1, value=100, label="trees in the forest", show_value=True
    )
    fz_noise = mo.ui.slider(
        0.1, 0.5, step=0.05, value=0.35, label="noise", show_value=True
    )
    fz_depth = mo.ui.slider(
        1, 12, step=1, value=8, label="max depth per tree", show_value=True
    )
    mo.hstack([fz_trees, fz_noise, fz_depth], justify="start")
    return fz_depth, fz_noise, fz_trees


@app.cell
def forest_viz(
    COLORS, RandomForestClassifier, alt, fz_depth, fz_noise, fz_trees, mo, np, pd
):
    from sklearn.datasets import make_moons
    from sklearn.tree import DecisionTreeClassifier

    _X, _y = make_moons(400, noise=fz_noise.value, random_state=3)
    _Xtr, _ytr, _Xte, _yte = _X[:150], _y[:150], _X[150:], _y[150:]
    _rf = RandomForestClassifier(
        n_estimators=fz_trees.value, max_depth=fz_depth.value, random_state=0
    ).fit(_Xtr, _ytr)
    _single = DecisionTreeClassifier(max_depth=fz_depth.value, random_state=0).fit(
        _Xtr, _ytr
    )
    _gx, _gy = np.meshgrid(np.linspace(-1.7, 2.7, 44), np.linspace(-1.3, 1.8, 32))
    _G = np.c_[_gx.ravel(), _gy.ravel()]
    _dx, _dy = 4.4 / 43, 3.1 / 31

    def _surf(p, name):
        return pd.DataFrame(
            {
                "x": _G[:, 0] - _dx / 2,
                "x2": _G[:, 0] + _dx / 2,
                "y": _G[:, 1] - _dy / 2,
                "y2": _G[:, 1] + _dy / 2,
                "vote for class 1": p,
                "model": name,
            }
        )

    _small = pd.concat(
        [
            _surf(t.predict(_G).astype(float), f"tree {k + 1}")
            for k, t in enumerate(_rf.estimators_[:6])
        ]
    )
    _pts = pd.DataFrame({"x": _Xtr[:, 0], "y": _Xtr[:, 1], "class": _ytr.astype(str)})
    _enc = {
        "x": alt.X("x:Q", axis=None, scale=alt.Scale(domain=[-1.7, 2.7])),
        "x2": "x2:Q",
        "y": alt.Y("y:Q", axis=None, scale=alt.Scale(domain=[-1.3, 1.8])),
        "y2": "y2:Q",
        "color": alt.Color(
            "vote for class 1:Q",
            scale=alt.Scale(
                range=["#cfe9d7", "#ffffff", "#f3c5cb"], domain=[0, 0.5, 1]
            ),
        ),
    }
    _ptlayer = (
        alt.Chart(_pts)
        .mark_circle(size=12, opacity=0.9)
        .encode(
            x="x:Q",
            y="y:Q",
            color=alt.Color(
                "class:N",
                scale=alt.Scale(domain=["0", "1"], range=[COLORS["c0"], COLORS["c1"]]),
                legend=None,
            ),
        )
    )
    _multiples = (
        alt.layer(alt.Chart().mark_rect().encode(**_enc), _ptlayer, data=_small)
        .properties(width=130, height=95)
        .facet(facet=alt.Facet("model:N", title=None), columns=3, data=_small)
        .resolve_scale(color="shared")
    )
    _vote = _rf.predict_proba(_G)[:, 1]
    _big = (
        alt.Chart(_surf(_vote, "forest")).mark_rect().encode(**_enc) + _ptlayer
    ).properties(
        width=300,
        height=215,
        title=f"Forest vote, {fz_trees.value} trees (share of trees voting class 1)",
    )
    mo.vstack(
        [
            mo.hstack([_multiples, _big], justify="start", align="start"),
            mo.hstack(
                [
                    mo.stat(
                        f"{_single.score(_Xte, _yte):.0%}",
                        label="one tree, test accuracy",
                        bordered=True,
                    ),
                    mo.stat(
                        f"{_rf.score(_Xte, _yte):.0%}",
                        label="forest, test accuracy",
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

    1. Compare the six trees: same data, same settings, different bootstraps, and already quite different boundaries.
    2. Set **1 tree**: the forest is one jagged tree. Move up to 100: the vote smooths out and test accuracy rises above the single tree's.
    3. Raise the **noise**: single deep trees suffer most, because they fit the noise of their own data. Averaging many of them cancels much of it.
    """),
        kind="info",
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. Is the forest any good? Out-of-bag error

    Each tree never saw its out-of-bag samples, so they are a free test set. Run every sample down **only the trees that did not see it**, take the majority vote,
    and count how often it is wrong: that proportion is the **out-of-bag (OOB) error**.

    It also lets you **tune** the forest. The number of variables tried per split (`max_features`, `mtry` in R) defaults to **√(number of variables)** for classification.
    Try a few values above and below and keep the most accurate. The R video also checks that **500 trees** are enough by plotting the OOB error as trees are added.

    The data is the UCI **Cleveland heart disease** set used in the R video (the decision tree notebook uses it too). Its six missing values are filled in section 5; here the rows are simply dropped.
    """)
    return


@app.cell
def heart_data(np, pd):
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
        na_values="?",
    )
    heart_y = (heart_raw["hd"] > 0).astype(int).to_numpy()
    heart_X = heart_raw.drop(columns="hd")
    heart_cat = ["sex", "cp", "fbs", "restecg", "exang", "slope", "ca", "thal"]
    heart_complete = heart_X.notna().all(axis=1).to_numpy()
    return heart_X, heart_cat, heart_complete, heart_raw, heart_y


@app.cell
def oob_controls(mo):
    oob_run = mo.ui.run_button(label="Grow the forests (about 20 s)")
    oob_run
    return (oob_run,)


@app.cell
def oob_curves(
    COLORS,
    RandomForestClassifier,
    alt,
    heart_X,
    heart_complete,
    heart_y,
    mo,
    np,
    oob_run,
    pd,
):
    import warnings

    mo.stop(
        not oob_run.value,
        mo.md(
            "_Press the button to grow forests with 1 to 13 variables per split, up to 600 trees each._"
        ),
    )
    _X, _y = heart_X[heart_complete].to_numpy(), heart_y[heart_complete]
    _rows = []
    with warnings.catch_warnings():
        warnings.simplefilter(
            "ignore"
        )  # very small forests leave some samples without OOB votes
        for _mf in (1, 2, 3, 4, 6, 9, 13):
            _rf = RandomForestClassifier(
                n_estimators=10,
                max_features=_mf,
                oob_score=True,
                warm_start=True,
                random_state=42,
            )
            for _n in range(10, 601, 10):
                _rf.set_params(n_estimators=_n).fit(_X, _y)
                _rows.append(
                    {
                        "trees": _n,
                        "variables per split": _mf,
                        "OOB error": 1 - _rf.oob_score_,
                    }
                )
    oob_df = pd.DataFrame(_rows)
    _final = oob_df[oob_df["trees"] == 600].set_index("variables per split")[
        "OOB error"
    ]
    _chart = (
        alt.Chart(oob_df)
        .mark_line()
        .encode(
            x="trees:Q",
            y=alt.Y(
                "OOB error:Q", scale=alt.Scale(zero=False), axis=alt.Axis(format="%")
            ),
            color=alt.Color("variables per split:O", scale=alt.Scale(scheme="viridis")),
            strokeWidth=alt.condition(
                alt.datum["variables per split"] == 3, alt.value(3.5), alt.value(1.5)
            ),
        )
        .properties(
            width="container",
            height=280,
            title="OOB error as trees are added (thick = 3 ≈ √13, the default)",
        )
    )
    _bars = (
        alt.Chart(_final.reset_index())
        .mark_bar(color=COLORS["oob"])
        .encode(
            x="variables per split:O", y=alt.Y("OOB error:Q", axis=alt.Axis(format="%"))
        )
        .properties(width=280, height=180, title="OOB error with 600 trees")
    )
    mo.vstack(
        [
            _chart,
            mo.hstack(
                [
                    _bars,
                    mo.md(
                        f"{_X.shape[0]} patients, {_X.shape[1]} variables. Lowest OOB error with 600 trees: **{_final.min():.1%}** using **{_final.idxmin()}** variables per split."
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

    1. Look at the first 50 trees: the OOB error jumps around, then settles. Once the lines are flat, adding more trees does not help (the R video: 500 is enough, 1000 changes nothing).
    2. Compare 1 variable per split with 13 (= all variables, which is plain bagging): too few gives weak trees, all of them gives similar trees. The best is usually near √13 ≈ 3.
    3. The differences between neighbouring settings are small and partly noise: another `random_state` can change the winner.
    """),
        kind="info",
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4. Similarity: the proximity matrix (Part 2)

    A random forest defines similarity in its own way: **two samples are similar if they end up in the same leaf**.
    Run all samples down a tree; every pair that shares a leaf gets **+1** in the **proximity matrix**. Repeat for every tree, then divide by the number of trees.

    The video's toy example has four patients and a pretend forest of **10 trees**. Patient 4 has missing values (section 5). Step through the trees:
    """)
    return


@app.cell
def matrix_stepper_class(anywidget, traitlets):
    class ProximityStepper(anywidget.AnyWidget):
        """Step through trees: shows the leaf groups of the current tree and the accumulated proximity counts."""

        _esm = r"""
    function render({ model, el }) {
      const ctl = document.createElement("div"); el.appendChild(ctl);
      const wrap = document.createElement("div"); Object.assign(wrap.style, { display: "flex", gap: "28px", alignItems: "flex-start", marginTop: "8px", font: "14px sans-serif", flexWrap: "wrap" });
      el.appendChild(wrap);
      const go = d => { const n = model.get("trees").length; model.set("i", Math.max(0, Math.min(n, model.get("i") + d))); model.save_changes(); };
      for (const [t, d] of [["⏮", -99], ["◀ tree", -1], ["tree ▶", 1], ["⏭", 99]]) { const b = document.createElement("button"); b.textContent = t; b.style.marginRight = "4px"; b.onclick = () => go(d); ctl.appendChild(b); }
      const div = document.createElement("label"); div.style.marginLeft = "10px";
      const cb = document.createElement("input"); cb.type = "checkbox"; cb.checked = model.get("divide");
      cb.onchange = () => { model.set("divide", cb.checked); model.save_changes(); };
      div.append(cb, " divide by the number of trees"); ctl.appendChild(div);
      function draw() {
        const T = model.get("trees"), i = model.get("i"), n = model.get("n");
        const M = Array.from({ length: n }, () => new Array(n).fill(0)), fresh = new Set();
        T.slice(0, i).forEach((leaves, k) => leaves.forEach(g => g.forEach(a => g.forEach(b => { if (a !== b) { M[a - 1][b - 1]++; if (k === i - 1) fresh.add(`${a - 1},${b - 1}`); } }))));
        const leafHtml = i === 0 ? "<i>no trees yet</i>" : T[i - 1].map(g => `<span style="display:inline-block;margin:3px;padding:6px 10px;border-radius:14px;background:${g.length > 1 ? "rgba(108,91,123,0.25)" : "rgba(128,128,128,0.12)"}">leaf: ${g.map(s => "S" + s).join(", ")}</span>`).join("");
        const d = model.get("divide") ? T.length : 1;
        let tbl = `<table style="border-collapse:collapse"><tr><td></td>${M.map((_, j) => `<th style="padding:4px 10px">S${j + 1}</th>`).join("")}</tr>`;
        M.forEach((row, a) => { tbl += `<tr><th style="padding:4px 10px">S${a + 1}</th>` + row.map((v, b) => {
          const bg = a === b ? "rgba(128,128,128,0.15)" : fresh.has(`${a},${b}`) ? "rgba(241,143,1,0.45)" : `rgba(108,91,123,${Math.min(0.6, v / T.length)})`;
          return `<td style="padding:6px 12px;text-align:center;background:${bg};border:1px solid rgba(128,128,128,0.3)">${a === b ? "–" : (d > 1 ? (v / d).toFixed(1) : v)}</td>`; }).join("") + "</tr>"; });
        tbl += "</table>";
        wrap.innerHTML = `<div style="max-width:300px"><b>tree ${i} of ${T.length}</b><br>${leafHtml}<br><small>orange cells = pairs that share a leaf in this tree</small></div><div>${tbl}</div>`;
      }
      model.on("change:i", draw); model.on("change:divide", draw); draw();
    }
    export default { render };
    """
        trees = traitlets.List(traitlets.List(traitlets.List(traitlets.Int()))).tag(
            sync=True
        )
        n = traitlets.Int(4).tag(sync=True)
        i = traitlets.Int(0).tag(sync=True)
        divide = traitlets.Bool(False).tag(sync=True)

    return (ProximityStepper,)


@app.cell
def toy_table(mo, pd):
    toy = pd.DataFrame(
        {
            "sample": ["S1", "S2", "S3", "S4"],
            "chest pain": ["No", "Yes", "Yes", "Yes"],
            "good blood circulation": ["No", "Yes", "Yes", "No"],
            "blocked arteries": ["No", "Yes", "No", None],
            "weight": [125.0, 180.0, 210.0, None],
            "heart disease": ["No", "Yes", "No", "No"],
        }
    )
    mo.ui.table(toy, selection=None)
    return (toy,)


@app.cell
def toy_stepper(ProximityStepper, mo):
    TOY_TREES = [
        [[1], [2], [3, 4]],
        [[1], [2, 3, 4]],
        [[1], [2], [3, 4]],
        [[1, 4], [2], [3]],
        [[1, 2], [3, 4]],
        [[1], [2], [3, 4]],
        [[1], [2], [3, 4]],
        [[1, 2], [3, 4]],
        [[1], [2], [3, 4]],
        [[1, 3], [2], [4]],
    ]
    toy_stepper = mo.ui.anywidget(ProximityStepper(trees=TOY_TREES, n=4))
    toy_stepper
    return (TOY_TREES,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5. Filling in missing data with proximities

    Patient 4 has no value for *blocked arteries* and *weight*. The idea: **make an initial guess that could be bad, then refine it**.

    1. **Initial guess** from the patients with the **same class** (S4 has no heart disease, like S1 and S3): the most common value (*No*) and the **median** weight, (125 + 210) / 2 = **167.5**.
    2. Build a forest, compute the proximities (above, after 10 trees: S4 is 0.1 close to S1, 0.1 to S2, 0.8 to S3).
    3. **Refine:** for a category, compare the **average proximity** of each value; for a number, take the **proximity-weighted average**.
    4. Repeat steps 2 and 3 six or seven times, until the guesses stop changing.
    """)
    return


@app.cell
def toy_impute(TOY_TREES, mo, np, toy):
    _P = np.zeros((4, 4))
    for _leaves in TOY_TREES:
        for _g in _leaves:
            for _a in _g:
                for _b in _g:
                    if _a != _b:
                        _P[_a - 1, _b - 1] += 1
    _P /= len(TOY_TREES)
    _p4 = _P[3, :3]
    _w = toy["weight"].to_numpy()[:3]
    _ba = toy["blocked arteries"].to_numpy()[:3]
    _avg = {v: float(_p4[_ba == v].mean()) for v in ("Yes", "No")}
    _wavg = float((_p4 / _p4.sum() * _w).sum())
    mo.md(
        f"""
    | | initial guess | refined with proximities |
    |---|---|---|
    | blocked arteries | No (2 of 2 healthy patients) | average proximity: Yes = {_avg["Yes"]:.2f}, No = {_avg["No"]:.2f} → **{max(_avg, key=_avg.get)}** |
    | weight | median = 167.5 | {" + ".join(f"{p / _p4.sum():.1f} × {w:g}" for p, w in zip(_p4, _w))} = **{_wavg:.1f}** |

    These are the video's numbers: 0.1 vs 0.45 for *blocked arteries* and **198.5** for weight.
    """
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Does it work on real data?

    The heart data has a few real gaps (`ca` and `thal`), but their true values are unknown. To **measure** the method, hide a share of a column whose values *are* known,
    fill them in, and compare with the truth. Baseline: the class-wise median or mode (the initial guess). The OOB error is printed per iteration, like R's `rfImpute`.
    """)
    return


@app.cell
def impute_controls(mo):
    imp_col = mo.ui.dropdown(
        ["thalach", "oldpeak", "chol", "age", "ca", "thal", "cp"],
        value="thalach",
        label="column to hide",
    )
    imp_frac = mo.ui.slider(
        0.05, 0.4, step=0.05, value=0.2, label="share hidden", show_value=True
    )
    imp_iters = mo.ui.slider(1, 8, step=1, value=5, label="iterations", show_value=True)
    imp_run = mo.ui.run_button(label="Hide, impute and compare")
    mo.hstack([imp_col, imp_frac, imp_iters, imp_run], justify="start", wrap=True)
    return imp_col, imp_frac, imp_iters, imp_run


@app.cell
def rf_impute_fn(RandomForestClassifier, np):
    def proximity(rf, X):
        """Share of trees in which two samples land in the same leaf."""
        _leaves = rf.apply(X)
        _P = np.zeros((len(X), len(X)))
        for _t in range(_leaves.shape[1]):
            _P += _leaves[:, _t][:, None] == _leaves[:, _t][None, :]
        _P /= _leaves.shape[1]
        np.fill_diagonal(_P, 0)
        return _P

    def rf_impute(X, y, cat_cols, iters=5, n_trees=300, seed=0):
        """Breiman's proximity imputation (like R's rfImpute). Returns the filled frame, the initial guess and the OOB error per iteration."""
        X = X.copy()
        _miss = X.isna()
        for _c in X.columns[_miss.any()]:  # initial guess: class-wise median / mode
            for _k in np.unique(y):
                _rows = (y == _k) & _miss[_c].to_numpy()
                _obs = X.loc[(y == _k) & ~_miss[_c].to_numpy(), _c]
                X.loc[_rows, _c] = (
                    _obs.mode().iloc[0] if _c in cat_cols else _obs.median()
                )
        initial = X.copy()
        oob = []
        for _it in range(iters):
            _rf = RandomForestClassifier(
                n_estimators=n_trees, oob_score=True, random_state=seed + _it
            ).fit(X.to_numpy(), y)
            oob.append(1 - _rf.oob_score_)
            _P = proximity(_rf, X.to_numpy())
            for _c in X.columns[_miss.any()]:
                _obs = ~_miss[_c].to_numpy()
                _vals = X.loc[_obs, _c].to_numpy()
                for _i in np.where(_miss[_c].to_numpy())[0]:
                    _w = _P[_i, _obs]
                    if _w.sum() == 0:
                        continue
                    if _c in cat_cols:
                        _cats = np.unique(_vals)
                        X.iloc[_i, X.columns.get_loc(_c)] = _cats[
                            np.argmax([_w[_vals == v].mean() for v in _cats])
                        ]
                    else:
                        X.iloc[_i, X.columns.get_loc(_c)] = float(
                            (_w * _vals).sum() / _w.sum()
                        )
        return X, initial, oob

    return proximity, rf_impute


@app.cell
def impute_compare(
    COLORS,
    alt,
    heart_X,
    heart_cat,
    heart_complete,
    heart_y,
    imp_col,
    imp_frac,
    imp_iters,
    imp_run,
    mo,
    np,
    pd,
    rf_impute,
):
    mo.stop(not imp_run.value, mo.md("_Choose a column and press the button._"))
    _X = heart_X[heart_complete].reset_index(drop=True)
    _y = heart_y[heart_complete]
    _rng = np.random.default_rng(1)
    _hide = _rng.random(len(_X)) < imp_frac.value
    _truth = _X.loc[_hide, imp_col.value].to_numpy()
    _Xm = _X.copy()
    _Xm.loc[_hide, imp_col.value] = np.nan
    _filled, _init, _oob = rf_impute(_Xm, _y, heart_cat, iters=imp_iters.value)
    _cat = imp_col.value in heart_cat
    _f, _i0 = (
        _filled.loc[_hide, imp_col.value].to_numpy(),
        _init.loc[_hide, imp_col.value].to_numpy(),
    )
    if _cat:
        _m1, _m0, _lab = (
            float((_f == _truth).mean()),
            float((_i0 == _truth).mean()),
            "share correct",
        )
    else:
        _m1, _m0, _lab = (
            float(np.abs(_f - _truth).mean()),
            float(np.abs(_i0 - _truth).mean()),
            "mean absolute error",
        )
    _oobchart = (
        alt.Chart(
            pd.DataFrame({"iteration": np.arange(1, len(_oob) + 1), "OOB error": _oob})
        )
        .mark_line(point=True, color=COLORS["oob"])
        .encode(
            x="iteration:O",
            y=alt.Y(
                "OOB error:Q", axis=alt.Axis(format="%"), scale=alt.Scale(zero=False)
            ),
        )
        .properties(width=240, height=180, title="OOB error per iteration")
    )
    _cmp = pd.DataFrame(
        {"truth": _truth, "initial guess": _i0, "proximity imputation": _f}
    )
    _scatter = (
        alt.Chart(_cmp.melt("truth", var_name="method", value_name="filled"))
        .mark_circle(size=50, opacity=0.7)
        .encode(
            x="truth:Q",
            y="filled:Q",
            color=alt.Color(
                "method:N",
                scale=alt.Scale(
                    domain=["initial guess", "proximity imputation"],
                    range=[COLORS["ghost"], COLORS["bag"]],
                ),
            ),
        )
        .properties(width=280, height=180, title="Filled value vs hidden truth")
    )
    mo.vstack(
        [
            mo.hstack(
                [
                    mo.stat(
                        f"{_m0:.3g}",
                        label=f"{_lab}: class-wise median/mode",
                        bordered=True,
                    ),
                    mo.stat(
                        f"{_m1:.3g}",
                        label=f"{_lab}: proximity imputation",
                        bordered=True,
                    ),
                    mo.stat(
                        f"{int(_hide.sum())}", label="values hidden", bordered=True
                    ),
                ],
                justify="start",
            ),
            mo.hstack([_oobchart, _scatter], justify="start"),
            mo.md(
                "Proximity imputation helps most for columns that the other columns predict well. For a column that is nearly independent of the rest, no method can do much better than the median."
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 6. Clustering any kind of data: 1 − proximity as a distance

    Proximity 1 means "as close as can be", so **1 − proximity is a distance**. From a distance matrix you can draw a **heat map** or an **MDS plot**,
    no matter whether the data are numbers, ranks or categories: if a tree can use it, the forest can measure similarity with it.
    Below: the heart patients after imputing `ca` and `thal` with the method above, then an MDS plot of 1 − proximity.
    """)
    return


@app.cell
def mds_controls(mo):
    mds_run = mo.ui.run_button(label="Impute, grow 500 trees and draw the MDS plot")
    mds_run
    return (mds_run,)


@app.cell
def mds_plot(
    COLORS,
    RandomForestClassifier,
    alt,
    heart_X,
    heart_cat,
    heart_y,
    mds_run,
    mo,
    np,
    pd,
    proximity,
    rf_impute,
):
    from sklearn.manifold import MDS

    mo.stop(not mds_run.value, mo.md("_Press the button (about 10 s)._"))
    _filled, _init, _oob = rf_impute(heart_X, heart_y, heart_cat, iters=4)
    _rf = RandomForestClassifier(n_estimators=500, oob_score=True, random_state=42).fit(
        _filled.to_numpy(), heart_y
    )
    _P = proximity(_rf, _filled.to_numpy())
    np.fill_diagonal(_P, 1)
    _D = 1 - _P
    _xy = MDS(
        n_components=2,
        dissimilarity="precomputed",
        random_state=0,
        n_init=1,
        max_iter=300,
    ).fit_transform(_D)
    _df = pd.DataFrame(
        {
            "MDS1": _xy[:, 0],
            "MDS2": _xy[:, 1],
            "heart disease": np.where(heart_y == 1, "yes", "no"),
            "imputed": heart_X.isna()
            .any(axis=1)
            .map({True: "had missing values", False: ""}),
            "age": heart_X["age"],
            "ca": _filled["ca"],
            "thal": _filled["thal"],
        }
    )
    _chart = (
        alt.Chart(_df)
        .mark_point(filled=True, size=45, opacity=0.75)
        .encode(
            x="MDS1:Q",
            y="MDS2:Q",
            color=alt.Color(
                "heart disease:N",
                scale=alt.Scale(
                    domain=["no", "yes"], range=[COLORS["c0"], COLORS["c1"]]
                ),
            ),
            shape=alt.Shape("imputed:N", legend=None),
            tooltip=["heart disease", "imputed", "age", "ca", "thal"],
        )
        .properties(
            width="container",
            height=360,
            title="MDS plot of 1 − proximity (each point is a patient)",
        )
    )
    _missing_rows = heart_X.index[heart_X.isna().any(axis=1)]
    mo.vstack(
        [
            _chart,
            mo.md(
                f"OOB error of the final forest: **{1 - _rf.oob_score_:.1%}**. Imputed values for the six incomplete patients: "
                + ", ".join(
                    f"#{r}: ca = {_filled.loc[r, 'ca']:g}, thal = {_filled.loc[r, 'thal']:g}"
                    for r in _missing_rows
                )
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 7. A new patient with a missing value

    For a new sample the class is unknown, so the class-wise guess is not possible. The video's trick:

    1. make **two copies** of the patient, one labelled *heart disease* and one labelled *no heart disease*,
    2. fill the missing value of each copy as if that label were true,
    3. run both copies down the forest; the copy that the forest **labels correctly more often** wins, and its label is the prediction.

    Pick a patient, hide one value, and compare. (Step 2 uses the class-wise median or mode here, the initial guess.)
    """)
    return


@app.cell
def new_controls(heart_X, mo):
    new_idx = mo.ui.slider(
        0, len(heart_X) - 1, step=1, value=7, label="patient row", show_value=True
    )
    new_col = mo.ui.dropdown(
        ["ca", "thal", "cp", "thalach", "oldpeak"], value="ca", label="hide this value"
    )
    mo.hstack([new_idx, new_col], justify="start")
    return new_col, new_idx


@app.cell
def new_patient(
    RandomForestClassifier,
    heart_X,
    heart_cat,
    heart_complete,
    heart_y,
    mo,
    new_col,
    new_idx,
    np,
    pd,
):
    _train = heart_complete.copy()
    _train[new_idx.value] = False  # the new patient is not in the training data
    _Xtr, _ytr = heart_X[_train], heart_y[_train]
    _rf = RandomForestClassifier(n_estimators=300, random_state=0).fit(
        _Xtr.to_numpy(), _ytr
    )
    _row = heart_X.iloc[[new_idx.value]].copy()
    _true_val = _row[new_col.value].iloc[0]
    _rows = []
    for _k, _name in ((0, "no heart disease"), (1, "heart disease")):
        _copy = _row.copy()
        _obs = _Xtr.loc[_ytr == _k, new_col.value]
        _copy[new_col.value] = (
            _obs.mode().iloc[0] if new_col.value in heart_cat else _obs.median()
        )
        _votes = np.array(
            [t.predict(_copy.fillna(0).to_numpy())[0] for t in _rf.estimators_]
        )
        _rows.append(
            {
                "copy labelled": _name,
                f"guessed {new_col.value}": _copy[new_col.value].iloc[0],
                "trees agreeing with the label": int((_votes == _k).sum()),
            }
        )
    _df = pd.DataFrame(_rows)
    _win = _df.loc[_df["trees agreeing with the label"].idxmax(), "copy labelled"]
    mo.vstack(
        [
            mo.ui.table(_df, selection=None),
            mo.md(
                f"Hidden true value: **{_true_val:g}** · prediction: **{_win}** · actual: **{'heart disease' if heart_y[new_idx.value] else 'no heart disease'}**"
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ## 8. Quiz
    """)
    return


@app.cell
def quiz(mo):
    quiz_questions = {
        "q1": (
            "A bootstrapped dataset is drawn…",
            [
                "without replacement",
                "with replacement, same size as the data",
                "from the test set",
            ],
            "with replacement, same size as the data",
        ),
        "q2": (
            "About how much of the data is out-of-bag for each tree?",
            ["none", "about one third", "half"],
            "about one third",
        ),
        "q3": (
            "At each split, a random forest tree considers…",
            [
                "all variables",
                "a random subset of the variables",
                "only one fixed variable",
            ],
            "a random subset of the variables",
        ),
        "q4": (
            "Bagging means…",
            [
                "bootstrapping + aggregating the votes",
                "pruning the trees",
                "boosting the errors",
            ],
            "bootstrapping + aggregating the votes",
        ),
        "q5": (
            "The out-of-bag error is…",
            [
                "the training error of one tree",
                "the share of out-of-bag samples the forest misclassifies",
                "the test error on new data",
            ],
            "the share of out-of-bag samples the forest misclassifies",
        ),
        "q6": (
            "Default variables per split for classification?",
            ["√(number of variables)", "number of variables / 3", "all of them"],
            "√(number of variables)",
        ),
        "q7": (
            "Two samples get proximity +1 for a tree when…",
            [
                "they have the same class",
                "they end up in the same leaf",
                "they are both out-of-bag",
            ],
            "they end up in the same leaf",
        ),
        "q8": (
            "Proximity imputation of a number uses…",
            [
                "the median only",
                "a proximity-weighted average",
                "the most common value",
            ],
            "a proximity-weighted average",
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

    | step | what happens | knob |
    |---|---|---|
    | 1. bootstrap | sample the data with replacement; ≈ 1/3 is out-of-bag | – |
    | 2. random subsets | each split chooses from a random subset of variables | `max_features` / `mtry` (√p for classification, p/3 for regression) |
    | 3. repeat | hundreds of different trees | `n_estimators` (check that the OOB error is flat) |
    | use | every tree votes, the majority wins (**bagging** = bootstrap + aggregate) | – |
    | evaluate | out-of-bag error: each sample is judged only by trees that did not see it | – |
    | proximity | share of trees where two samples share a leaf; 1 − proximity is a distance (heat map, MDS) | – |
    | missing data | initial class-wise guess, then proximity-weighted refinement, 4–7 iterations; new samples: two labelled copies | iterations |
    """)
    return


if __name__ == "__main__":
    app.run()
