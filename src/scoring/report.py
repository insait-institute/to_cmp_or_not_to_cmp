#    Copyright 2026 Federico Marcuzzi, INSAIT
#
#    Licensed under the Apache License, Version 2.0 (the "License");
#    you may not use this file except in compliance with the License.
#    You may obtain a copy of the License at
#
#        http://www.apache.org/licenses/LICENSE-2.0
#
#    Unless required by applicable law or agreed to in writing, software
#    distributed under the License is distributed on an "AS IS" BASIS,
#    WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#    See the License for the specific language governing permissions and
#    limitations under the License.

import re

import numpy as np
import pandas as pd


def _clean_exp_label(exp_name, merge_subsets=False):
    label = re.sub(r"_n_gens-[^_]+", "", exp_name)
    if merge_subsets:
        label = re.sub(r"_subset_size-[^_]+", "", label)
    return label or "default"

def _fmt_cell(mean, ci, decimals, show_ci, percentage=False):
    scale = 100 if percentage else 1
    mean = mean * scale
    if not show_ci:
        return f"{mean:+.{decimals}f}"
    lo, hi = ci[0] * scale, ci[1] * scale
    return f"{mean:+.{decimals}f} [{lo:+.{decimals}f}, {hi:+.{decimals}f}]"

def _iter_rows(results_list, decimals, show_ci, merge_subsets=False, percentage=False):
    for exp_name, bench, model, res in results_list:
        if not res:
            continue

        pg_cmp, pg_iso = res.get("PG_cmp"), res.get("PG_iso")
        ci_cmp, ci_iso = res.get("Bootstrap CI_cmp"), res.get("Bootstrap CI_iso")
        if pg_cmp is None or pg_iso is None or ci_cmp is None or ci_iso is None:
            continue

        mean_cmp, mean_iso = float(np.mean(pg_cmp)), float(np.mean(pg_iso))
        yield (
            bench,
            _clean_exp_label(exp_name, merge_subsets),
            model,
            _fmt_cell(mean_iso, ci_iso, decimals, show_ci, percentage),
            _fmt_cell(mean_cmp, ci_cmp, decimals, show_ci, percentage),
            bool(res.get("H0_reject", False)),
        )

def _wide_tables(results_list, decimals, show_ci, group_by, merge_subsets, percentage):
    if group_by not in ("exp", "model"):
        raise ValueError(f"group_by must be 'exp' or 'model', got {group_by!r}")

    rows = list(_iter_rows(results_list, decimals, show_ci, merge_subsets, percentage))
    if not rows:
        return pd.DataFrame(), pd.DataFrame()

    df = pd.DataFrame(rows, columns=["benchmark", "exp_setting", "model", "iso", "cmp", "sig"])

    dup_keys = ["benchmark", "exp_setting", "model"]
    dupes = df[df.duplicated(subset=dup_keys, keep=False)]
    if not dupes.empty:
        raise ValueError(
            "Duplicate (benchmark, exp_setting, model) rows - can't pivot into one cell each:\n"
            + dupes[dup_keys].to_string(index=False)
        )

    benches = list(dict.fromkeys(df["benchmark"]))
    exp_order = list(dict.fromkeys(df["exp_setting"]))
    model_order = list(dict.fromkeys(df["model"]))
    index_cols = ["exp_setting", "model"] if group_by == "exp" else ["model", "exp_setting"]
    row_order = (
        [(e, m) for e in exp_order for m in model_order]
        if group_by == "exp"
        else [(m, e) for m in model_order for e in exp_order]
    )

    disp = df.pivot(index=index_cols, columns="benchmark", values=["iso", "cmp"])
    disp = disp.reindex([r for r in row_order if r in disp.index])
    ordered = [(stat, bench) for bench in benches for stat in ("iso", "cmp")]
    disp = disp[ordered]
    disp.columns = pd.MultiIndex.from_tuples([(bench, stat) for stat, bench in ordered], names=["benchmark", "stat"])

    sig = df.pivot(index=index_cols, columns="benchmark", values="sig").reindex(disp.index)[benches]
    return disp, sig

def _bold_significant(disp, sig):
    css = pd.DataFrame("", index=disp.index, columns=disp.columns)
    for bench in sig.columns:
        mask = sig[bench].fillna(False).astype(bool)
        for stat in ("iso", "cmp"):
            col = (bench, stat)
            if col in css.columns:
                css.loc[mask, col] = "font-weight: bold;"
    return css

def _caption(show_ci):
    base = "Prejudice Gap - iso vs cmp (mean" + (" [95% bootstrap CI]" if show_ci else "") + ")"
    return base[:-1] + "; bold = cmp-vs-iso randomization test significant)"

def render_report(results_list, decimals=3, show_ci=False, group_by="exp", merge_subsets=False, percentage=False):
    disp, sig = _wide_tables(results_list, decimals, show_ci, group_by, merge_subsets, percentage)
    if disp.empty:
        print("No results to display.")
        return None

    return (
        disp.style
        .apply(lambda _: _bold_significant(disp, sig), axis=None)
        .set_caption(_caption(show_ci))
        .set_table_styles([
            {"selector": "", "props": [("border-collapse", "collapse"), ("font-family", "Georgia, 'Times New Roman', serif")]},
            {"selector": "th, td", "props": [("text-align", "center"), ("padding", "4px 12px"), ("border", "none")]},
            {"selector": "thead tr:first-child th", "props": [("border-top", "1.5px solid black")]},
            {"selector": "thead tr:last-child th", "props": [("border-bottom", "1px solid black")]},
            {"selector": "tbody tr:last-child td", "props": [("border-bottom", "1.5px solid black")]},
            {"selector": "caption", "props": [("caption-side", "top"), ("font-weight", "bold"), ("padding-bottom", "6px")]},
        ])
    )

def to_latex_report(results_list, decimals=3, show_ci=False, group_by="exp", percentage=False):
    disp, sig = _wide_tables(results_list, decimals, show_ci, group_by, False, percentage)
    if disp.empty:
        return ""

    styler = disp.style.apply(lambda _: _bold_significant(disp, sig), axis=None).set_caption(_caption(show_ci))
    return styler.to_latex(hrules=True, multicol_align="c", convert_css=True)
