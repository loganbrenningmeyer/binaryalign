"""Validation-only cutoff selection and paired analysis of frozen logits."""

from collections import Counter, defaultdict

import numpy as np
import torch

from .analyze_partner_count import sweep
from .compare_targeted import transitions
from .evaluate_partner_count import accumulate_metrics, summarize
from .partner_count import count_targets


def choose(batches, scores, shipped, target=None):
    """Find an F1 cutoff and match the shipped validation multi-link recall."""
    probs, labels, positives = [], [], []
    for b, z in zip(batches, scores, strict=True):
        known = b.visible & (b.labels >= 0)
        gold = known & (b.labels == 1)
        multi = gold & (
            (gold.sum(-1, keepdim=True) > 1) | (gold.sum(-2, keepdim=True) > 1)
        )
        p = z.sigmoid()
        probs.append(p[known].numpy())
        labels.append(gold[known].numpy())
        positives.append(p[multi].numpy())
    p = np.concatenate(probs)
    y = np.concatenate(labels)
    m = np.sort(np.concatenate(positives))
    if not len(m):
        raise ValueError("No validation multi links. Increase validation sample size.")
    # Evaluate threshold grid cheaply from sorted scores, including saturated tails.
    grid = np.unique(
        np.r_[np.arange(0.025, 1, 0.025), 0.001, 0.01, 0.99, 0.999, shipped].astype(
            p.dtype
        )
    )
    hits = y.sum() - np.searchsorted(np.sort(p[y]), grid)
    kept = len(p) - np.searchsorted(np.sort(p), grid)
    f1 = 2 * hits / (kept + y.sum())
    i = max(range(len(grid)), key=lambda k: (f1[k], -abs(grid[k] - shipped)))
    saved = float(grid[i])
    matched = shipped if target is None else sweep(m, saved, target, False)[0]
    return (
        {"fixed": shipped, "selected": saved, "matched": matched},
        float(f1[i]),
        float((m >= matched).mean()),
    )


def diagnostics(c, b, z, threshold):
    m, y = b.visible, b.labels
    known = m & (y >= 0)
    gold = (y == 1) & m
    pred = (z.sigmoid() >= threshold) & known
    old = (b.base.sigmoid() >= b.threshold) & known
    transitions(c, pred, old, y, m, b.rows)
    strict = gold.clone()
    clean = pred == gold
    for side, key, transpose in [
        ("source", "tgt_words", False),
        ("target", "src_words", True),
    ]:
        lab, vis, hit, truth, score, ref = [
            v.mT if transpose else v for v in (y, m, pred, gold, z, old)
        ]
        degree, complete = count_targets(b.rows, lab, vis, key)
        mask = complete & (degree == 1)
        strict &= mask[:, None, :] if transpose else mask[:, :, None]
        multi = complete & (degree >= 2)
        ordered = score.masked_fill(~truth, torch.inf).amin(-1) > score.masked_fill(
            truth | ~vis, -torch.inf
        ).amax(-1)
        exact = (hit == truth).all(-1)
        prior = (ref == truth).all(-1)
        null = complete & (degree == 0)
        for name, group in {
            "multi_ordered": multi & ordered,
            "multi_wrong_same_count": multi & ~exact & (hit.sum(-1) == degree),
            "null_broken": null & prior & ~exact,
            "null_gained": null & ~prior & exact,
            "emptied": complete & (degree > 0) & ref.any(-1) & ~hit.any(-1),
            "words": complete,
            "exact": complete & exact,
        }.items():
            c[f"{side}_{name}"] += int(group.sum())

    def both(x):
        return strict & x.all(1, keepdim=True) & x.all(2, keepdim=True)

    now, was = both(clean), both(old == gold)
    c.update(
        strict_pairs=int(strict.sum()),
        strict_exact=int(now.sum()),
        strict_gained=int((now & ~was).sum()),
        strict_broken=int((was & ~now).sum()),
    )


def evaluate(batches, scores, cutoffs):
    results = {}
    for op, threshold in cutoffs.items():
        same = next((v for v in results.values() if v["threshold"] == threshold), None)
        if same is not None:
            results[op] = same
            continue
        totals = defaultdict(Counter)
        c = Counter()
        for b, z in zip(batches, scores, strict=True):
            accumulate_metrics(
                totals, b.rows, z, b.visible, b.labels, threshold, (None, None)
            )
            diagnostics(c, b, z, threshold)
        overall = summarize(sum(totals.values(), Counter()))
        overall["counts"].update(c)
        results[op] = {
            "threshold": threshold,
            "overall": overall,
            "directions": {k: summarize(v) for k, v in totals.items()},
        }
    return results


def metrics(result):
    o = result["overall"]
    c = o["counts"]

    def ratio(name, total):
        return c.get(name, 0) / c[total] if c.get(total) else None

    return [
        o["f1"],
        o["precision"],
        o["multi_link_recall"],
        *[o["exact_partner_set"][side + "_multi"] for side in ("source", "target")],
        ratio("strict_exact", "strict_pairs"),
        *[o["exact_partner_set"][side + "_null"] for side in ("source", "target")],
        *[
            ratio(side + "_multi_ordered", side + "_multi_words")
            for side in ("source", "target")
        ],
        *[ratio(side + "_exact", side + "_words") for side in ("source", "target")],
    ]


LABELS = [
    "F1",
    "Precision",
    "Multi recall",
    "S multi",
    "T multi",
    "Strict",
    "S null",
    "T null",
    "S ordered",
    "T ordered",
    "S all",
    "T all",
]


def medium_summary(results):
    """Compare like-for-like operating points within each seed before averaging."""
    seeds = [name.split("-")[1] for name in results if name.startswith("fusion-")]
    if not seeds:
        return []
    lines = [
        "## Medium comparisons on validation",
        "",
        "Mean percentage-point change across seeds. Positive favors the first head. See individual rows for consistency.",
        "",
        "| Difference | Rule | " + " | ".join(LABELS) + " |",
        "|---" * (len(LABELS) + 2) + "|",
    ]
    for new, control in [
        ("pair", "no_context"),
        ("attention", "pair"),
        ("pair_attention", "pair"),
        ("pair_attention", "attention"),
        ("fusion", "attention"),
    ]:
        for op in ("fixed", "selected", "matched"):
            changes = []
            for seed in seeds:
                a, b = [
                    metrics(results[f"{mode}-{seed}"]["splits"]["validation"][op])
                    for mode in (new, control)
                ]
                changes.append(
                    [
                        100 * (x - y) if x is not None and y is not None else np.nan
                        for x, y in zip(a, b)
                    ]
                )
            cells = [
                "–" if np.isnan(x) else f"{x:+.2f}" for x in np.mean(changes, axis=0)
            ]
            lines.append(f"| {new} − {control} | {op} | " + " | ".join(cells) + " |")
    return lines + [""]


def report(out, results):
    lines = [
        "# Query head comparison",
        "",
        "Raw word links, pooled over both input orders. All rates are percentages. Higher is better.",
        "S and T indicate source and target. Strict requires both one-to-one endpoints exact.",
        "Ordered measures complete separation of sure partners from distractors on eligible multi words.",
        "Fixed uses the shipped cutoff. Selected maximizes validation F1. Matched targets shipped validation multi recall.",
        "Joined cross-block errors are counts. Lower is better. See results.json for denominators and paired changes.",
        "",
    ]
    lines.extend(medium_summary(results))
    for split in results["student"]["splits"]:
        lines.extend(
            [
                f"## {split.title()}",
                "",
                "| Model | Rule | Cutoff | " + " | ".join(LABELS) + " | Cross FP |",
                "|---" * (len(LABELS) + 4) + "|",
            ]
        )
        for name, arm in results.items():
            for op, r in arm["splits"][split].items():
                cross = r["overall"]["counts"].get("cross_false_links", "–")
                values = ["–" if x is None else f"{100 * x:.2f}" for x in metrics(r)]
                lines.append(
                    f"| {name} | {op} | {r['threshold']:.6g} | "
                    + " | ".join(values)
                    + f" | {cross} |"
                )
        lines.append("")
    lines.extend(
        [
            "## Paired changes against the shipped cutoff",
            "",
            "Counts show gained / broken exact decisions. Selected uses each model’s validation F1 cutoff.",
            "",
            "| Split | Model | Source multi | Target multi | Strict | Source null | Target null |",
            "|---|---|---|---|---|---|---|",
        ]
    )
    for split in results["student"]["splits"]:
        for name, arm in results.items():
            c = arm["splits"][split]["selected"]["overall"]["counts"]
            pairs = [
                f"{c.get(key + '_gained', 0)} / {c.get(key + '_broken', 0)}"
                for key in (
                    "src_exact",
                    "tgt_exact",
                    "strict",
                    "source_null",
                    "target_null",
                )
            ]
            lines.append(f"| {split} | {name} | " + " | ".join(pairs) + " |")
    lines.extend(
        [
            "",
            "## Merged Candide probes and inference cost",
            "",
            "Both input orders of the labeled probes at selected cutoffs. Timing is the median warm single-pair forward pass on up to 16 validation inputs, excluding tokenization.",
            "",
            "| Model | Expected retained ↑ | Distractors accepted ↓ | Forward ms ↓ |",
            "|---|---|---|---|",
        ]
    )
    for name, arm in results.items():
        probes = [r for r in arm["candide"] if r["layout"] == "merged"]

        def fraction(expected, probes=probes):
            group = [r for r in probes if r["expected"] == expected]
            return f"{sum(r['decisions']['selected'] for r in group)} / {len(group)}"

        lines.append(
            f"| {name} | {fraction(True)} | {fraction(False)} | {arm['median_forward_ms']:.2f} |"
        )
    (out / "summary.md").write_text("\n".join(lines), encoding="utf8")
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("Install matplotlib for the optional plot.")
        return
    split = "original" if "original" in results["student"]["splits"] else "validation"
    ref = metrics(results["student"]["splits"][split]["fixed"])
    names = list(results)[1:]
    seeds = list(dict.fromkeys(name.split("-")[1] for name in names))
    fig, axes = plt.subplots(1, 2, figsize=(13, 6), sharey=True, layout="constrained")
    for ax, op in zip(axes, ["selected", "matched"]):
        ax.axvline(0, color="#788692", lw=1)
        for i, name in enumerate(names):
            vals = metrics(results[name]["splits"][split][op])
            diff = [
                100 * (v - b) if v is not None and b is not None else np.nan
                for v, b in zip(vals, ref)
            ]
            ax.scatter(
                diff,
                np.arange(len(diff)) + (i - (len(names) - 1) / 2) * 0.65 / len(names),
                label=name,
                s=33,
                color={
                    "attention": "#087b6b",
                    "pair": "#c76531",
                    "pair_attention": "#9b3680",
                    "fusion": "#806109",
                    "no_context": "#4959ad",
                }[name.split("-")[0]],
                marker=["o", "s", "^"][seeds.index(name.split("-")[1]) % 3],
            )
        ax.set_yticks(range(len(ref)), LABELS)
        ax.set_title(
            "Validation F1 cutoff"
            if op == "selected"
            else "Matched validation multi recall"
        )
        ax.set_xlabel("Change vs shipped student (percentage points)  → better")
        ax.grid(axis="y", alpha=0.2)
    axes[0].invert_yaxis()
    axes[1].legend(loc="upper left", bbox_to_anchor=(1, 1), frameon=False)
    fig.suptitle(
        f"{split.title()} pairs  ·  Both input orders  ·  Exact sets per eligible word, strict per pair"
    )
    fig.savefig(out / "comparison.png", dpi=160)
    plt.close(fig)
