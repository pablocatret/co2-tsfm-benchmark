from __future__ import annotations

import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
TEX = ROOT / "manuscript/manuscript_ems.tex"
SUPP = ROOT / "manuscript/supplementary_ems.tex"
BIB = ROOT / "manuscript/references.bib"
FIGURES = ROOT / "results/figures"


def main() -> None:
    tex = TEX.read_text(encoding="utf-8")
    supp = SUPP.read_text(encoding="utf-8")
    bib = BIB.read_text(encoding="utf-8")

    labels = re.findall(r"\\label\{([^}]+)\}", tex)
    figure_macros = re.findall(
        r"\\manuscriptfigure\{([^}]+)\}\{.*?\}\{(fig:\d+)\}", tex, re.S
    )
    source_labels = labels + [label for _, label in figure_macros]
    refs = re.findall(r"\\(?:ref|eqref)\{([^}]+)\}", tex)
    cite_keys: list[str] = []
    for match in re.finditer(r"\\cite(?:p|t|author|year)?\{([^}]+)\}", tex):
        cite_keys.extend(key.strip() for key in match.group(1).split(","))
    bib_keys = re.findall(r"@\w+\s*\{\s*([^,]+)", bib)
    supp_figures = re.findall(r"\\includegraphics\[[^]]*\]\{([^}]+)\}", supp)

    duplicates = sorted({label for label in source_labels if source_labels.count(label) > 1})
    unresolved_refs = sorted(set(refs) - set(source_labels))
    unresolved_cites = sorted(set(cite_keys) - set(bib_keys))
    main_fig_names = [name for name, _ in figure_macros]
    required_main = [f"figure_{i:02d}_" for i in range(1, 11)]
    missing_main = [prefix for prefix in required_main if not any(n.startswith(prefix) for n in main_fig_names)]
    missing_supp = [path for path in supp_figures if not (ROOT / "manuscript" / path).exists()]
    # Supplement figures are referenced relative to manuscript/ at compile time.
    missing_supp = [p for p in supp_figures if not (ROOT / "manuscript" / p).exists()]
    actual_supp_images = [p for p in supp_figures if (ROOT / "manuscript" / p).exists()]
    stale_terms = [term for term in ("day of the annual maximum", "peak day", "peak-phase", "Environmental dependence") if term.lower() in tex.lower()]
    file_citations = re.findall(r"\b[^\s{}]+\.(?:csv|parquet|co2)\b", tex, re.I)

    checks = {
        "unique_labels": not duplicates,
        "references_resolve": not unresolved_refs,
        "citations_resolve": not unresolved_cites,
        "ten_main_figures": len(figure_macros) == 10 and not missing_main,
        "main_figure_labels_follow_presentation_order": [label for _,label in figure_macros] == [f"fig:{i}" for i in range(1,11)],
        "twenty_supplement_figures": len(actual_supp_images) == 20,
        "no_stale_phase_or_section_terms": not stale_terms,
        "no_data_filename_citations": not file_citations,
        "four_main_tables": {label for label in labels if re.fullmatch(r"tab:\d+", label)} == {"tab:1", "tab:2", "tab:3", "tab:4"},
        "equations_referencable": all(f"eq:{name}" in labels for name in ("context_iqr", "mae", "rmse", "mase", "skill", "smape", "interval_score", "harmonic", "amplitude_phase", "circular_phase_error", "hybrid", "calibration_scores", "calibration_apply", "calibration_symmetric")),
        "calibration_scope_current": "did not rearrange or calibrate provider output" not in tex and "Historical interval calibration was assessed separately" in tex,
        "supplementary_resolution_link_current": "reported separately in main-text Figure 10 and Table S23" in supp,
        "calibration_attribution_current": "most of the gain appears when asymmetry" not in tex and "97.5\\%" in tex,
    }
    details = {
        "duplicate labels": duplicates,
        "unresolved references": unresolved_refs,
        "unresolved citations": unresolved_cites,
        "missing main figure prefixes": missing_main,
        "supplement figure assets found": len(actual_supp_images),
        "missing supplementary assets": missing_supp,
        "stale terminology": stale_terms,
        "data-file citations": file_citations,
        "bibliography records": len(bib_keys),
    }
    print("\n".join(f"{'PASS' if passed else 'FAIL'} {name}" for name, passed in checks.items()))
    print("\n".join(f"{name}: {value}" for name, value in details.items()))
    if not all(checks.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
