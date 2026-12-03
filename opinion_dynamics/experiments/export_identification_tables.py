"""Export manuscript tables from completed CSV analysis; never evaluate models.

Run with the existing scientific Python environment::

    python -m opinion_dynamics.experiments.export_identification_tables --preview

Existing analysis and experiment files are fingerprinted and left unchanged.
Only the four new table exports, preview artifacts and export audit are written.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
import shutil
import subprocess
import textwrap

import numpy as np
import pandas as pd

from .analyze_identification_mse import (
    ANALYSIS_ROOT, DEFAULT_RUN, METRICS, REGIMES, benchmark_label,
    file_hash, ordered_groups, seed_clusters, t_interval,
)


OUTPUT = ANALYSIS_ROOT / DEFAULT_RUN.name
FILENAMES = (
    "paper_identification_main_compact.tex",
    "paper_identification_one_step.tex",
    "paper_identification_uncertainty.tex",
    "paper_identification_diagnostics_compact.tex",
)
# COCA is the source's model name, not a documented acronym expansion. Use a
# descriptive name for its implemented opinion-dependent gain, without inventing
# an academic attribution. Keep all other propagation-model names unabbreviated.
NAMES = {
    "laplacian": "Linear consensus",
    "coca": r"\shortstack[l]{Opinion-dependent\\gain (COCA)}",
    "hegselmannkrause": "Hegselmann--Krause",
    "friedkinjohnsen": "Friedkin--Johnsen",
    "nonlinearinfluence": "Nonlinear influence",
    "repulsion": "Attraction--repulsion",
}
PREDICTORS = ("persistence", *REGIMES)
PREDICTOR_NAMES = {
    "persistence": "Persistence", "single_shot": "Single-shot", "abundant": "Abundant-data",
}


def number(value):
    """Three significant figures, retaining trailing zeros and all signs."""
    assert np.isfinite(value)
    mantissa, exponent = f"{value:.2e}".split("e")
    return rf"${mantissa}\times10^{{{int(exponent)}}}$"


def interval(row):
    """Mean and both saved endpoints, with a shared power of ten; no clipping."""
    mean, low, high = (float(row[k]) for k in ("mean", "ci_low", "ci_high"))
    assert all(np.isfinite([mean, low, high])) and low <= mean <= high
    exponent = int(np.floor(np.log10(abs(mean)))) if mean else 0
    scale = 10.0 ** exponent
    a, b, c = (f"{v / scale:#.3g}" for v in (mean, low, high))
    return rf"$({a}\;[{b},\,{c}])\times10^{{{exponent}}}$"


def selected(frame, scenario, dynamic, predictor, metric=None):
    part = frame[(frame.scenario_class == scenario) & (frame.dynamics == dynamic)
                 & (frame.predictor == predictor)]
    if metric is not None:
        part = part[part.metric == metric]
    assert len(part) == 1, (scenario, dynamic, predictor, metric)
    return part.iloc[0]


def panel(headers, rows, title="", breaks=()):
    return dict(headers=headers, rows=rows, title=title, breaks=breaks)


def table(caption, label, panels, note=""):
    return dict(caption=caption, label=label, panels=panels, note=note)


def latex(spec):
    lines = [
        "% Requires only booktabs in the manuscript preamble.",
        "% Exported from saved completed analysis; no fitting or prediction.",
        r"\begin{table*}[t]", r"\centering", r"\footnotesize",
        r"\setlength{\tabcolsep}{" + ("6pt" if spec["label"] == "tab:identification-uncertainty" else "3pt") + "}",
        r"\renewcommand{\arraystretch}{1.12}",
        r"\caption{" + spec["caption"] + "}", r"\label{" + spec["label"] + "}",
    ]
    for i, part in enumerate(spec["panels"]):
        if i:
            lines.append(r"\par\medskip")
        if part["title"]:
            lines.append(r"\textit{" + part["title"] + r"}\par\smallskip")
        n = len(part["headers"])
        # First two columns are textual; uncertainty also has an identifier.
        left = 3 if spec["label"] == "tab:identification-uncertainty" else 2
        if spec["label"] == "tab:identification-diagnostics-compact":
            left = 2 if i else 1
        lines += [r"\begin{tabular}{@{}" + "l" * left + "c" * (n - left) + "@{}}",
                  r"\toprule", " & ".join(part["headers"]) + r" \\", r"\midrule"]
        for j, row in enumerate(part["rows"]):
            assert len(row) == n
            if j in part["breaks"]:
                lines.append(r"\midrule")
            lines.append(" & ".join(row) + r" \\")
        lines += [r"\bottomrule", r"\end{tabular}"]
    if spec["note"]:
        lines += [r"\par\smallskip", r"\parbox{\textwidth}{\footnotesize " + spec["note"] + "}"]
    return "\n".join(lines + [r"\end{table*}", ""])


def compact(absolute, metric, main):
    rows = []
    for scenario, dynamic in ordered_groups():
        rows.append([benchmark_label(scenario), NAMES[dynamic], *[
            number(selected(absolute, scenario, dynamic, p, metric)["mean"])
            for p in PREDICTORS]])
    caption = (
        "Five-step campaign-local prediction MSE (averaged over steps 1--5 between "
        "interventions; lower is better). Persistence holds the observed campaign-start "
        "state fixed. Entries are means; 95\\% confidence intervals and paired comparisons "
        "are in Table~\\ref{tab:identification-uncertainty}, and Friedkin--Johnsen failure "
        "diagnostics are in Table~\\ref{tab:identification-diagnostics-compact}."
    ) if main else (
        "One-step prediction MSE (means; lower is better). Persistence predicts the true "
        "sampling input. Confidence intervals and paired comparisons are in "
        "Table~\\ref{tab:identification-uncertainty}."
    )
    headers = ["Benchmark", "Propagation model", "Persistence",
               r"\shortstack{Single-shot\\identifier}",
               r"\shortstack{Abundant-data\\identifier}"]
    return table(caption, "tab:identification-main-compact" if main else "tab:identification-one-step",
                 [panel(headers, rows, breaks=(6,))])


def uncertainty(absolute, paired):
    panels = []
    for metric, title in (("campaign_mse", "Five-step campaign-local MSE"),
                          ("one_step_mse", "One-step MSE")):
        rows = []
        for scenario, dynamic in ordered_groups():
            for p in REGIMES:
                rows.append([benchmark_label(scenario) if p == REGIMES[0] else "",
                             NAMES[dynamic] if p == REGIMES[0] else "", PREDICTOR_NAMES[p],
                             interval(selected(absolute, scenario, dynamic, p, metric)),
                             interval(selected(paired, scenario, dynamic, p, "delta_" + metric))])
        panels.append(panel(["Benchmark", "Propagation model", "Identifier",
                             r"\shortstack{Learned MSE\\mean [95\% CI]}",
                             r"\shortstack{Learned minus persistence\\mean [95\% CI]}"],
                            rows, title, breaks=(12,)))
    note = (
        "Intervals use five seed clusters (Student-$t$, 4 degrees of freedom). "
        "Average squared errors over agents, steps, trajectories/patterns and learning "
        "seeds within environments; then average the fixed opinion grid within Generic "
        "topology seeds or fixed families within Structured environment seeds. Paired "
        "differences follow the same hierarchy. Persistence is measured once per "
        "environment/trajectory and reused for pairing; neither trajectories nor learning "
        "seeds are independent topology replicates. Intervals are conditional on these "
        "fixed grids/families and are untruncated, including negative endpoints."
    )
    return table("Identification uncertainty and paired persistence comparisons. "
                 "Entries are means [complete 95\\% Student-$t$ confidence intervals]; "
                 "negative learned-minus-persistence differences favor learning. Lower MSE is better.",
                 "tab:identification-uncertainty", panels, note)


def diagnostics(absolute, failures):
    rows = []
    for p in PREDICTORS:
        group = (absolute, "unstructured_random", "friedkinjohnsen", p)
        overall = selected(*group, "campaign_mse")
        rows.append([PREDICTOR_NAMES[p], number(overall["mean"]), number(overall["median"]),
                     number(selected(*group, "first_campaign_mse")["mean"]),
                     number(selected(*group, "later_campaign_mse")["mean"])])
    failures_rows = []
    indicators = ("campaign_outside_trajectory", "full_outside_trajectory",
                  "campaign_nonfinite_trajectory", "full_nonfinite_trajectory")
    for scenario, dynamic in ordered_groups():
        for p in REGIMES:
            record = selected(failures, scenario, dynamic, p)
            if not any(record[k + "_count"] for k in indicators):
                continue
            assert scenario == "unstructured_random"
            cells = []
            for key in indicators:
                count, n = int(record[key + "_count"]), int(record.n_trajectories)
                percent = f"{100 * count / n:#.3g}" if count else "0"
                cells.append(rf"{count}/{n} ({percent}\%)")
            failures_rows.append([NAMES[dynamic], PREDICTOR_NAMES[p], *cells])
    note = (
        "All cases are retained, without clipping or filtering. Means follow the "
        "five-cluster hierarchy; medians describe trajectory-averaged "
        "environment/learning-seed cases (75 per learned identifier, 25 for persistence), "
        "not pooled time points or cluster medians. First/later entries are mean MSEs "
        "over campaign 1/campaigns 2--20. The first campaign is uncontrolled in both "
        "validation patterns. Failure cells give count/total (percentage) of validation "
        "rollouts with any prediction outside $[0,1]$ or any nonfinite value, separately "
        "for campaign-local and uninterrupted full-horizon prediction. These correlated "
        "rollouts are descriptive, not independent inferential units. All omitted "
        "benchmark/identifier groups have zero failures (750 rollouts per Generic "
        "identifier/model; 450 per Structured identifier/model). No campaign-local "
        "rollout is nonfinite; the 61 nonfinite full-horizon rollouts are retained in "
        "the saved full-horizon results."
    )
    return table("Prediction reliability and initial-transient diagnostics. "
                 "The Generic Friedkin--Johnsen mean includes severe failures; "
                 "the median is a separately labeled descriptive statistic. Lower MSE is better.",
                 "tab:identification-diagnostics-compact", [
                     panel(["Predictor", "5-step mean", "5-step median", "First mean", "Later mean"],
                           rows, "Generic Friedkin--Johnsen: campaign-local MSE"),
                     panel(["Propagation model", "Identifier", r"\shortstack{Local outside\\$[0,1]$}",
                            r"\shortstack{Full outside\\$[0,1]$}", r"\shortstack{Local\\nonfinite}",
                            r"\shortstack{Full\\nonfinite}"], failures_rows,
                           "All benchmark/identifier groups with nonzero failures (Generic)"),
                 ], note)


def verify_saved_analysis(output, absolute, paired, failures):
    """Audit the saved inference hierarchy; never read/recompute predictions."""
    expected = set(ordered_groups())
    assert len(ordered_groups()) == len(expected) == 9
    assert set(zip(absolute.scenario_class, absolute.dynamics)) == expected
    assert absolute.n_clusters.eq(5).all() and paired.n_clusters.eq(5).all()
    assert not absolute.duplicated(["scenario_class", "dynamics", "predictor", "metric"]).any()
    cases = pd.read_csv(output / "paired_per_environment_seed.csv", float_precision="round_trip")
    baseline = pd.read_csv(output / "persistence_per_environment.csv", float_precision="round_trip")
    assert len(cases) == 1170 and len(baseline) == 195
    assert baseline.environment_id.is_unique
    assert not cases.duplicated(["environment_id", "predictor", "learning_seed"]).any()
    baseline_trajectories = pd.read_csv(output / "persistence_per_trajectory.csv", float_precision="round_trip")
    assert len(baseline_trajectories) == 1950
    assert not baseline_trajectories.duplicated(["environment_id", "pattern", "trajectory"]).any()
    all_cases = pd.concat([cases, baseline], ignore_index=True)
    for name, summaries, source, metrics in (
        ("prediction_independent_units.csv", absolute, all_cases, METRICS),
        ("paired_independent_units.csv", paired, cases, ["delta_" + m for m in METRICS]),
    ):
        saved = pd.read_csv(output / name, float_precision="round_trip")
        computed = seed_clusters(source, metrics)
        keys = ["scenario_class", "dynamics", "predictor", "unit"]
        left, right = (frame.set_index(keys).sort_index()[metrics] for frame in (computed, saved))
        np.testing.assert_allclose(left, right, rtol=2e-13, atol=1e-18)
        for _, row in summaries.iterrows():
            values = saved[(saved.scenario_class == row.scenario_class)
                           & (saved.dynamics == row.dynamics) & (saved.predictor == row.predictor)]
            assert len(values) == 5
            np.testing.assert_allclose(t_interval(values[row.metric]),
                                       row[["mean", "ci_low", "ci_high"]].to_numpy(dtype=float),
                                       rtol=2e-13, atol=1e-18)
    # Persistence is used once per environment, and shared for the paired means.
    for scenario, dynamic in ordered_groups():
        for metric in ("campaign_mse", "one_step_mse"):
            base = selected(absolute, scenario, dynamic, "persistence", metric)
            assert base.n_cases == base.n_environments == (25 if scenario == "unstructured_random" else 15)
            for p in REGIMES:
                learned = selected(absolute, scenario, dynamic, p, metric)
                delta = selected(paired, scenario, dynamic, p, "delta_" + metric)
                np.testing.assert_allclose(learned["mean"] - base["mean"], delta["mean"], rtol=2e-13)
    fj = selected(failures, "unstructured_random", "friedkinjohnsen", "single_shot")
    assert (fj.campaign_outside_trajectory_count, fj.full_outside_trajectory_count,
            fj.full_nonfinite_trajectory_count) == (454, 481, 61)
    assert failures.campaign_nonfinite_trajectory_count.sum() == 0
    for scenario, dynamic in ordered_groups():
        for p in REGIMES:
            record = selected(failures, scenario, dynamic, p)
            assert record.n_trajectories == (750 if scenario == "unstructured_random" else 450)
    return dict(rows_per_compact_table=9, learned_intervals=36, paired_intervals=36,
                independent_clusters=5, student_t_df=4,
                unique_persistence_environments=195, unique_persistence_trajectories=1950,
                cluster_hierarchy_verified=True, negative_interval_endpoints_retained=True)


def plain(text):
    text = re.sub(r"\\shortstack(?:\[l\])?\{(.*?)\}",
                  lambda m: m[1].replace(r"\\", "\n"), text)
    text = re.sub(r"Table~\\ref\{([^}]+)\}", lambda m: "Table " + {
        "tab:identification-uncertainty": "III", "tab:identification-diagnostics-compact": "IV",
    }[m[1]], text)
    return text.replace(r"\%", "%").replace("--", "–").replace("~", " ")


def render_previews(specs, output):
    """Render at IEEE text width and 8pt, without installing a TeX toolchain.

    This is a measured typography preview, not an IEEEtran compilation. Keep a
    compilable IEEEtran harness alongside it for systems with a TeX installation.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    preview = output / "table_preview"
    preview.mkdir(exist_ok=True)
    harness = [r"\documentclass[journal]{IEEEtran}", r"\usepackage{booktabs}",
               r"\begin{document}"]
    for name in FILENAMES:
        harness.extend([rf"\input{{../{name}}}", r"\clearpage"])
    harness += [r"\end{document}", ""]
    harness_path = preview / "identification_tables_ieee.tex"
    harness_path.write_text("\n".join(harness), encoding="utf-8")
    widths = {}
    with plt.rc_context({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
                         "font.size": 8, "mathtext.fontset": "stix", "pdf.fonttype": 42}), \
            PdfPages(preview / "identification_tables_preview.pdf") as pdf:
        for index, (name, spec) in enumerate(specs.items(), 1):
            fig = plt.figure(figsize=(7.16, 9.25), dpi=180)
            ax = fig.add_axes([0, 0, 1, 1])
            ax.set_xlim(0, 515.52)
            ax.set_ylim(666, 0)
            ax.axis("off")
            renderer = fig.canvas.get_renderer()

            def measure(text):
                artist = ax.text(0, 0, plain(text), fontsize=8)
                box = artist.get_window_extent(renderer=renderer)
                artist.remove()
                return box.width * 72 / fig.dpi, box.height * 72 / fig.dpi

            def paragraph(text, y, prefix=""):
                # Wrap prose while leaving inline mathematics unbroken.
                lines = textwrap.wrap(prefix + plain(text), width=130)
                ax.text(0, y, "\n".join(lines), va="top", fontsize=8, linespacing=1.2)
                return y + len(lines) * 10 + 7

            y = paragraph(spec["caption"], 10, f"TABLE {index}. ")
            part_widths = []
            for part in spec["panels"]:
                if part["title"]:
                    ax.text(257.76, y, plain(part["title"]), ha="center", va="top", style="italic")
                    y += 16
                all_rows = [part["headers"], *part["rows"]]
                sizes = [[measure(cell) for cell in row] for row in all_rows]
                col_widths = [max(row[c][0] for row in sizes) for c in range(len(all_rows[0]))]
                gap = 12 if spec["label"] == "tab:identification-uncertainty" else 6
                total = sum(col_widths) + gap * (len(col_widths) - 1)
                assert total <= 515.52, f"{name} too wide at 8pt: {total:.1f}pt"
                part_widths.append(round(total, 2))
                x0 = (515.52 - total) / 2
                ax.plot([x0, x0 + total], [y, y], color="black", linewidth=.8)
                y += 5
                for j, (row, size) in enumerate(zip(all_rows, sizes)):
                    if j - 1 in part["breaks"]:
                        ax.plot([x0, x0 + total], [y, y], color="black", linewidth=.5)
                        y += 5
                    height = max(10.752, max(v[1] for v in size) + 1.5)
                    x = x0
                    for c, cell in enumerate(row):
                        left = c < (3 if spec["label"] == "tab:identification-uncertainty" else 2)
                        if spec["label"] == "tab:identification-diagnostics-compact":
                            left = c < (1 if len(row) == 5 else 2)
                        ax.text(x if left else x + col_widths[c] / 2, y + height / 2,
                                plain(cell), va="center", ha="left" if left else "center", fontsize=8)
                        x += col_widths[c] + gap
                    y += height
                    if j == 0:
                        ax.plot([x0, x0 + total], [y, y], color="black", linewidth=.5)
                        y += 5
                ax.plot([x0, x0 + total], [y, y], color="black", linewidth=.8)
                y += 15
            if spec["note"]:
                y = paragraph(spec["note"], y)
            assert y <= 656, f"{name} too tall: {y:.1f}pt"
            widths[name] = dict(panel_widths_pt=part_widths, height_pt=round(y, 2))
            fig.savefig(preview / name.replace(".tex", ".png"), dpi=180)
            pdf.savefig(fig)
            plt.close(fig)
    engine = next((p for exe in ("pdflatex", "lualatex", "xelatex") if (p := shutil.which(exe))), None)
    if engine:
        for _ in range(2):
            subprocess.run([engine, "-no-shell-escape", "-halt-on-error", "-interaction=nonstopmode",
                            harness_path.name], cwd=preview, check=True, capture_output=True, timeout=60)
        log = harness_path.with_suffix(".log").read_text(errors="replace")
        assert "Overfull" not in log and "undefined references" not in log
    return dict(method="Matplotlib typography preview; Times New Roman / STIX, 8pt",
                ieee_text_width_pt=515.52, ieee_text_height_pt=666,
                actual_latex_compilation=bool(engine), dimensions=widths)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    parser.add_argument("--preview", action="store_true")
    args = parser.parse_args()
    output = args.output_dir.resolve()
    assert output == OUTPUT.resolve(), "Use the completed analysis directory"
    manifest = json.loads((output / "ANALYSIS_MANIFEST.json").read_text())
    assert manifest["status"] == "success" and manifest["model_cases"] == 1170
    assert not manifest["benchmark_rerun"] and not manifest["model_fitting"]
    # A before/after digest checks preservation during this export, rather than
    # assuming the historical inventory predates all other authorized work.
    protected = set(Path(p) for p in json.loads((output / "source_inventory_before.json").read_text()))
    protected.update(p for p in DEFAULT_RUN.rglob("*") if p.is_file())
    protected.update(p for p in output.rglob("*") if p.is_file()
                     and p.name not in FILENAMES and p.name != "TABLE_EXPORT_AUDIT.json"
                     and "table_preview" not in p.parts)
    protected.add(Path(__file__).with_name("analyze_identification_mse.py"))
    print(f"Fingerprinting {len(protected)} existing result/source files (read-only)", flush=True)
    def fingerprint():
        with ThreadPoolExecutor(max_workers=4) as pool:
            return dict(pool.map(lambda p: (str(p), file_hash(p)), sorted(protected)))
    before = fingerprint()
    for name, digest in manifest.get("numeric_output_sha256", {}).items():
        assert before[str(output / name)] == digest, f"Saved numeric analysis changed: {name}"
    frames = [pd.read_csv(output / name, float_precision="round_trip") for name in
              ("prediction_summary.csv", "paired_comparison_summary.csv", "failure_counts.csv")]
    absolute, paired, failures = frames
    checks = verify_saved_analysis(output, *frames)
    specs = dict(zip(FILENAMES, [compact(absolute, "campaign_mse", True),
                                compact(absolute, "one_step_mse", False),
                                uncertainty(absolute, paired), diagnostics(absolute, failures)]))
    for name, spec in specs.items():
        content = latex(spec)
        assert content.count(r"\begin{table*}") == content.count(r"\end{table*}") == 1
        assert content.count(r"\begin{tabular}") == content.count(r"\end{tabular}")
        if name in FILENAMES[:2]:
            assert len(re.findall(r"^(?:Generic|Structured) &", content, re.MULTILINE)) == 9
            assert len(re.findall(r"\$-?\d\.\d{2}\\times10", content)) == 27
        (output / name).write_text(content, encoding="utf-8")
    preview = render_previews(specs, output) if args.preview else None
    after = fingerprint()
    assert before == after, "An existing experiment, result or source file changed during export"
    audit = dict(source="saved completed analysis CSVs only", checks=checks,
                 benchmark_rerun=False, training=False, validation_simulation=False,
                 existing_files_unchanged=True, protected_file_count=len(protected),
                 protected_sha256=before,
                 exported_sha256={name: file_hash(output / name) for name in FILENAMES},
                 preview=preview)
    (output / "TABLE_EXPORT_AUDIT.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in audit.items() if k != "protected_sha256"}, indent=2))


if __name__ == "__main__":
    main()
