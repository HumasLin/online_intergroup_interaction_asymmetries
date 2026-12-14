#!/usr/bin/env python3
"""
H3 — hierarchy-indicating linguistic accommodation contrasts
=============================================================

A = majority-associated / White-labeled message
I = minority-associated / Non-White-labeled message

IMPORTANT:
Pair codes are REPLY_PARENT.
The reply/child is the accommodator.
The parent is the message being accommodated.

The four basic dyadic patterns are:
    A->A
    I->I
    A->I
    I->A

The hypotheses are NOT about these four basic patterns independently.
They are about three hierarchy-indicating contrasts built from SIX
left/right coordination quantities:

H3a: majority is accommodated more than minority
    (1) {A,I}->A
    (2) {A,I}->I
    Difference H3a = (1) - (2)

H3b: minority accommodates more than majority
    (3) I->{A,I}
    (4) A->{A,I}
    Difference H3b = (3) - (4)

H3c: minority accommodates majority more than majority accommodates minority
    (5) I->A
    (6) A->I
    Difference H3c = (5) - (6)

Coordination statistic for each LIWC feature c:
    Coord(c) =
        P(reply uses c | parent uses c)
        - P(reply uses c)

Overall coordination = mean Coord(c) across the 13 LIWC features.

BOOTSTRAP
---------
Within each subreddit, each bootstrap replicate:

1. Samples WHOLE THREADS with replacement.
2. Retains all parent-reply pairs belonging to sampled threads.
3. From the SAME resampled set of threads, computes all six quantities:
       (1) {A,I}->A
       (2) {A,I}->I
       (3) I->{A,I}
       (4) A->{A,I}
       (5) I->A
       (6) A->I
4. Computes the three differences:
       H3a = (1) - (2)
       H3b = (3) - (4)
       H3c = (5) - (6)
5. Repeats this 5,000 times.

This preserves the covariance between the two sides of each contrast.

Within each subreddit:
    bootstrap SE = SD of the 5,000 difference estimates
    percentile 95% CI = [2.5th, 97.5th percentile]

META-ANALYSIS
-------------
The inferential quantities pooled across subreddits are the THREE DIFFERENCES:
    H3a, H3b, H3c

Each subreddit contributes:
    observed contrast estimate
    bootstrap SE

The pooled model is a random-effects meta-analysis with REML tau^2.

The six individual coordination quantities are saved descriptively with their
own bootstrap SEs/CIs, but are NOT treated as six separate hypotheses.

INPUT
-----
sociolect_data.parquet

Required columns:
    subreddit
    id
    parent_id
    type
    demo
    link_id_index
    13 LIWC features

OUTPUT
------
Per-subreddit:
    h3_subreddit_six_quantities.csv
    h3_subreddit_three_differences.csv

Pooled:
    h3_reml_three_differences.csv

Full bootstrap replicates:
    boot/boot_XXX_<subreddit>.npz

USAGE
-----
One subreddit:
    python h3_thread_bootstrap_corrected.py \
        --input sociolect_data.parquet \
        --outdir h3_thread_bootstrap_5000 \
        --array-index 0

Combine after all subreddit jobs finish:
    python h3_thread_bootstrap_corrected.py \
        --outdir h3_thread_bootstrap_5000 \
        --combine
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.optimize import minimize_scalar
from scipy.stats import norm


# =============================================================================
# CONFIG
# =============================================================================

LIWC_FEATURES = [
    "article",
    "allnone",
    "certitude",
    "conj",
    "discrep",
    "ipron",
    "negate",
    "prep",
    "quantity",
    "tentat",
    "i",
    "we",
    "you",
]

A_RAW_LABEL = "White"

# Pair code = REPLY_PARENT
BASIC_PAIR_CODES = [
    "A_A",
    "I_A",
    "A_I",
    "I_I",
]


# Six left/right quantities exactly matching the hypothesis paragraph.
SIX_QUANTITIES = {
    "Q1_AI_to_A": {
        "label": "{A,I}->A",
        "codes": ("A_A", "I_A"),
    },
    "Q2_AI_to_I": {
        "label": "{A,I}->I",
        "codes": ("A_I", "I_I"),
    },
    "Q3_I_to_AI": {
        "label": "I->{A,I}",
        "codes": ("I_A", "I_I"),
    },
    "Q4_A_to_AI": {
        "label": "A->{A,I}",
        "codes": ("A_A", "A_I"),
    },
    "Q5_I_to_A": {
        "label": "I->A",
        "codes": ("I_A",),
    },
    "Q6_A_to_I": {
        "label": "A->I",
        "codes": ("A_I",),
    },
}


# Three hierarchy-indicating contrasts.
THREE_CONTRASTS = {
    "H3a": {
        "label": "({A,I}->A) - ({A,I}->I)",
        "left": "Q1_AI_to_A",
        "right": "Q2_AI_to_I",
    },
    "H3b": {
        "label": "I->{A,I} - A->{A,I}",
        "left": "Q3_I_to_AI",
        "right": "Q4_A_to_AI",
    },
    "H3c": {
        "label": "I->A - A->I",
        "left": "Q5_I_to_A",
        "right": "Q6_A_to_I",
    },
}


# =============================================================================
# HELPERS
# =============================================================================

def safe_slug(x: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(x))[:120]


def list_subreddits(input_path: str) -> list[str]:
    d = pd.read_parquet(
        input_path,
        columns=["subreddit"],
    )
    return sorted(
        d["subreddit"]
        .dropna()
        .astype(str)
        .unique()
        .tolist()
    )


def load_one_subreddit(
    input_path: str,
    subreddit: str,
    thread_col: str,
) -> pd.DataFrame:

    schema = pq.ParquetFile(
        input_path
    ).schema.names

    needed = [
        "subreddit",
        "id",
        "parent_id",
        "type",
        "demo",
        thread_col,
        *LIWC_FEATURES,
    ]

    missing = [
        x for x in needed
        if x not in schema
    ]

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    # Try parquet predicate pushdown.
    try:
        d = pd.read_parquet(
            input_path,
            columns=needed,
            filters=[
                ("subreddit", "==", subreddit)
            ],
        )
    except Exception:
        d = pd.read_parquet(
            input_path,
            columns=needed,
        )
        d = d[
            d["subreddit"].astype(str)
            == str(subreddit)
        ].copy()

    if d.empty:
        raise ValueError(
            f"No rows found for {subreddit}"
        )

    return d


# =============================================================================
# BUILD REPLY-PARENT PAIRS
# =============================================================================

def build_reply_parent_pairs(
    raw: pd.DataFrame,
    thread_col: str,
) -> pd.DataFrame:

    if raw.duplicated(
        ["subreddit", "id"]
    ).any():
        raise ValueError(
            "Duplicate (subreddit, id) keys."
        )

    parents = raw[
        [
            "subreddit",
            "id",
            "demo",
            *LIWC_FEATURES,
        ]
    ].rename(
        columns={
            "id": "id_parent",
            "demo": "demo_parent",
            **{
                f: f"{f}_parent"
                for f in LIWC_FEATURES
            },
        }
    )

    replies = raw.loc[
        raw["type"] != "post",
        [
            "subreddit",
            "id",
            "parent_id",
            "demo",
            thread_col,
            *LIWC_FEATURES,
        ],
    ].rename(
        columns={
            "id": "id_reply",
            "parent_id": "id_parent",
            "demo": "demo_reply",
            thread_col: "thread",
            **{
                f: f"{f}_reply"
                for f in LIWC_FEATURES
            },
        }
    )

    pairs = replies.merge(
        parents,
        on=[
            "subreddit",
            "id_parent",
        ],
        how="inner",
        validate="many_to_one",
        sort=False,
    )

    # Missing group labels cannot be classified as A or I.
    pairs = pairs.dropna(
        subset=[
            "demo_reply",
            "demo_parent",
            "thread",
        ]
    ).copy()

    reply_group = np.where(
        pairs["demo_reply"].eq(
            A_RAW_LABEL
        ),
        "A",
        "I",
    )

    parent_group = np.where(
        pairs["demo_parent"].eq(
            A_RAW_LABEL
        ),
        "A",
        "I",
    )

    # REPLY_PARENT
    pairs["pair_code"] = (
        pd.Series(
            reply_group,
            index=pairs.index,
        ).astype(str)
        + "_"
        + pd.Series(
            parent_group,
            index=pairs.index,
        ).astype(str)
    )

    return pairs[
        pairs["pair_code"].isin(
            BASIC_PAIR_CODES
        )
    ].copy()


# =============================================================================
# THREAD-LEVEL SUFFICIENT COUNTS
# =============================================================================

def build_thread_counts(
    pairs: pd.DataFrame,
):
    """
    counts[
        thread,
        basic_pair_code,
        LIWC_feature,
        stat
    ]

    stat:
        0 = number of pairs
        1 = reply uses feature
        2 = parent uses feature
        3 = reply AND parent use feature
    """

    threads = pd.Index(
        pd.unique(
            pairs["thread"]
        )
    )

    thread_map = pd.Series(
        np.arange(len(threads)),
        index=threads,
    )

    counts = np.zeros(
        (
            len(threads),
            len(BASIC_PAIR_CODES),
            len(LIWC_FEATURES),
            4,
        ),
        dtype=np.float64,
    )

    grouped = pairs.groupby(
        [
            "thread",
            "pair_code",
        ],
        sort=False,
        observed=True,
    )

    for (
        thread,
        pair_code,
    ), g in grouped:

        ti = int(
            thread_map.loc[
                thread
            ]
        )

        pi = BASIC_PAIR_CODES.index(
            pair_code
        )

        n = len(g)

        for fi, feat in enumerate(
            LIWC_FEATURES
        ):

            reply_use = (
                g[
                    f"{feat}_reply"
                ].to_numpy()
                > 0
            )

            parent_use = (
                g[
                    f"{feat}_parent"
                ].to_numpy()
                > 0
            )

            counts[
                ti,
                pi,
                fi,
                0,
            ] = n

            counts[
                ti,
                pi,
                fi,
                1,
            ] = reply_use.sum()

            counts[
                ti,
                pi,
                fi,
                2,
            ] = parent_use.sum()

            counts[
                ti,
                pi,
                fi,
                3,
            ] = np.logical_and(
                reply_use,
                parent_use,
            ).sum()

    return threads, counts


# =============================================================================
# COORDINATION
# =============================================================================

def coordination_from_counts(
    feature_counts: np.ndarray,
) -> float:
    """
    feature_counts shape:
        LIWC_feature x 4

    Coord_f =
        P(reply_f | parent_f)
        - P(reply_f)

    Return mean across LIWC features.
    """

    total = feature_counts[:, 0]
    reply = feature_counts[:, 1]
    parent = feature_counts[:, 2]
    both = feature_counts[:, 3]

    # Same logic as the existing coordination analysis:
    # a feature must occur in at least one parent message.
    if (
        np.any(total <= 0)
        or np.any(parent <= 0)
    ):
        return np.nan

    conditional = (
        both / parent
    )

    baseline = (
        reply / total
    )

    return float(
        np.mean(
            conditional
            - baseline
        )
    )


def compute_six_quantities(
    basic_counts: np.ndarray,
) -> dict[str, float]:
    """
    basic_counts shape:
        4 basic pair types
        x 13 LIWC features
        x 4 sufficient statistics

    For a pooled quantity such as {A,I}->A,
    we first pool all relevant MESSAGE PAIRS,
    then calculate the coordination statistic.

    This matches the substantive definition:
        all replies to A
    rather than averaging separate A->A and I->A
    coordination coefficients.
    """

    q = {}

    for (
        qname,
        spec,
    ) in SIX_QUANTITIES.items():

        indices = [
            BASIC_PAIR_CODES.index(
                code
            )
            for code
            in spec["codes"]
        ]

        pooled_counts = (
            basic_counts[
                indices
            ].sum(
                axis=0
            )
        )

        q[qname] = (
            coordination_from_counts(
                pooled_counts
            )
        )

    return q


def compute_three_differences(
    six: dict[str, float],
) -> dict[str, float]:

    out = {}

    for (
        hname,
        spec,
    ) in THREE_CONTRASTS.items():

        out[hname] = (
            six[
                spec["left"]
            ]
            -
            six[
                spec["right"]
            ]
        )

    return out


def compute_all_metrics(
    basic_counts: np.ndarray,
):
    six = compute_six_quantities(
        basic_counts
    )

    three = compute_three_differences(
        six
    )

    return six, three


# =============================================================================
# THREAD BOOTSTRAP
# =============================================================================

def thread_bootstrap(
    thread_counts: np.ndarray,
    n_boot: int,
    seed: int,
    batch_size: int,
):
    """
    Each replicate samples threads ONCE.

    The same sampled threads are used for all six quantities and all
    three differences, preserving covariance between the two sides
    of each hypothesis contrast.
    """

    rng = np.random.default_rng(
        seed
    )

    n_threads = (
        thread_counts.shape[0]
    )

    if n_threads < 2:
        raise ValueError(
            "Need at least 2 threads."
        )

    flat = thread_counts.reshape(
        n_threads,
        -1,
    )

    probabilities = np.full(
        n_threads,
        1.0 / n_threads,
    )

    six_store = {
        q: []
        for q
        in SIX_QUANTITIES
    }

    diff_store = {
        h: []
        for h
        in THREE_CONTRASTS
    }

    n_valid = 0
    attempts = 0

    max_attempts = max(
        n_boot * 20,
        n_boot + 1000,
    )

    while (
        n_valid < n_boot
        and attempts < max_attempts
    ):

        b = min(
            batch_size,
            n_boot - n_valid,
        )

        # Each row contains how many times
        # each complete thread was sampled.
        weights = rng.multinomial(
            n_threads,
            probabilities,
            size=b,
        )

        aggregate_counts = (
            weights
            @ flat
        ).reshape(
            b,
            thread_counts.shape[1],
            thread_counts.shape[2],
            thread_counts.shape[3],
        )

        attempts += b

        for i in range(b):

            six, three = (
                compute_all_metrics(
                    aggregate_counts[i]
                )
            )

            all_values = (
                list(
                    six.values()
                )
                +
                list(
                    three.values()
                )
            )

            # Require all six quantities to be
            # estimable in this common replicate.
            if not np.all(
                np.isfinite(
                    all_values
                )
            ):
                continue

            for q in SIX_QUANTITIES:
                six_store[q].append(
                    six[q]
                )

            for h in THREE_CONTRASTS:
                diff_store[h].append(
                    three[h]
                )

            n_valid += 1

            if n_valid >= n_boot:
                break

    if n_valid < n_boot:
        raise RuntimeError(
            f"Only {n_valid}/{n_boot} "
            f"valid bootstrap replicates "
            f"after {attempts} attempts."
        )

    six_store = {
        k: np.asarray(
            v,
            dtype=float,
        )
        for k, v
        in six_store.items()
    }

    diff_store = {
        k: np.asarray(
            v,
            dtype=float,
        )
        for k, v
        in diff_store.items()
    }

    return (
        six_store,
        diff_store,
    )


# =============================================================================
# SUMMARIES
# =============================================================================

def summarize_one_subreddit(
    subreddit: str,
    subreddit_index: int,
    pairs: pd.DataFrame,
    threads,
    thread_counts: np.ndarray,
    six_boot,
    diff_boot,
):
    observed_six, observed_diff = (
        compute_all_metrics(
            thread_counts.sum(
                axis=0
            )
        )
    )

    six_rows = []

    for qname, reps in (
        six_boot.items()
    ):

        six_rows.append({
            "subreddit_index":
                subreddit_index,
            "subreddit":
                subreddit,
            "quantity":
                qname,
            "description":
                SIX_QUANTITIES[
                    qname
                ]["label"],
            "estimate":
                observed_six[
                    qname
                ],
            "bootstrap_se":
                np.std(
                    reps,
                    ddof=1,
                ),
            "ci_lower":
                np.percentile(
                    reps,
                    2.5,
                ),
            "ci_upper":
                np.percentile(
                    reps,
                    97.5,
                ),
            "n_boot":
                len(reps),
            "n_threads":
                len(threads),
            "n_pairs":
                len(pairs),
        })

    diff_rows = []

    for hname, reps in (
        diff_boot.items()
    ):

        spec = THREE_CONTRASTS[
            hname
        ]

        diff_rows.append({
            "subreddit_index":
                subreddit_index,
            "subreddit":
                subreddit,
            "contrast":
                hname,
            "description":
                spec["label"],
            "left_quantity":
                spec["left"],
            "right_quantity":
                spec["right"],
            "left_estimate":
                observed_six[
                    spec["left"]
                ],
            "right_estimate":
                observed_six[
                    spec["right"]
                ],
            "difference_estimate":
                observed_diff[
                    hname
                ],
            "bootstrap_se_difference":
                np.std(
                    reps,
                    ddof=1,
                ),
            "difference_ci_lower":
                np.percentile(
                    reps,
                    2.5,
                ),
            "difference_ci_upper":
                np.percentile(
                    reps,
                    97.5,
                ),
            "n_boot":
                len(reps),
            "n_threads":
                len(threads),
            "n_pairs":
                len(pairs),
        })

    return (
        pd.DataFrame(
            six_rows
        ),
        pd.DataFrame(
            diff_rows
        ),
    )


# =============================================================================
# REML RANDOM-EFFECTS META-ANALYSIS
# =============================================================================

def reml_meta(
    estimate,
    se,
):
    y = np.asarray(
        estimate,
        dtype=float,
    )

    vi = (
        np.asarray(
            se,
            dtype=float,
        )
        ** 2
    )

    keep = (
        np.isfinite(y)
        &
        np.isfinite(vi)
        &
        (vi > 0)
    )

    y = y[keep]
    vi = vi[keep]

    k = len(y)

    if k < 2:
        raise ValueError(
            "Need at least 2 "
            "valid subreddit estimates."
        )

    def neg_restricted_loglik(
        tau2
    ):
        v = vi + tau2
        w = 1.0 / v

        mu = (
            np.sum(
                w * y
            )
            /
            np.sum(w)
        )

        resid = np.sum(
            w
            * (
                y - mu
            ) ** 2
        )

        return 0.5 * (
            np.sum(
                np.log(v)
            )
            +
            np.log(
                np.sum(w)
            )
            +
            resid
        )

    upper = max(
        np.var(
            y,
            ddof=1,
        ) * 100,
        np.max(vi) * 100,
        1e-8,
    )

    opt = minimize_scalar(
        neg_restricted_loglik,
        bounds=(
            0.0,
            upper,
        ),
        method="bounded",
        options={
            "xatol": 1e-12
        },
    )

    tau2 = max(
        0.0,
        float(
            opt.x
        ),
    )

    weights = 1.0 / (
        vi + tau2
    )

    pooled = float(
        np.sum(
            weights * y
        )
        /
        np.sum(
            weights
        )
    )

    pooled_se = float(
        np.sqrt(
            1.0
            /
            np.sum(
                weights
            )
        )
    )

    zcrit = norm.ppf(
        0.975
    )

    ci_lower = (
        pooled
        -
        zcrit
        * pooled_se
    )

    ci_upper = (
        pooled
        +
        zcrit
        * pooled_se
    )

    z = (
        pooled
        /
        pooled_se
    )

    p_value = float(
        2
        *
        norm.sf(
            abs(z)
        )
    )

    # Heterogeneity summaries.
    w_fixed = 1.0 / vi

    fixed_mean = (
        np.sum(
            w_fixed * y
        )
        /
        np.sum(
            w_fixed
        )
    )

    q = float(
        np.sum(
            w_fixed
            * (
                y
                -
                fixed_mean
            ) ** 2
        )
    )

    df = k - 1

    i2 = (
        max(
            0.0,
            (
                q - df
            )
            /
            q
            * 100.0,
        )
        if q > 0
        else 0.0
    )

    return {
        "k": k,
        "pooled_difference":
            pooled,
        "pooled_se":
            pooled_se,
        "ci_lower":
            ci_lower,
        "ci_upper":
            ci_upper,
        "z":
            z,
        "p_value":
            p_value,
        "tau2_REML":
            tau2,
        "Q":
            q,
        "I2_percent":
            i2,
    }


# =============================================================================
# COMBINE SUBREDDITS
# =============================================================================

def combine_results(
    outdir: Path,
):

    six_files = sorted(
        (
            outdir
            /
            "parts_six"
        ).glob(
            "six_*.csv"
        )
    )

    diff_files = sorted(
        (
            outdir
            /
            "parts_diff"
        ).glob(
            "diff_*.csv"
        )
    )

    if not six_files:
        raise FileNotFoundError(
            "No six-quantity "
            "part files found."
        )

    if not diff_files:
        raise FileNotFoundError(
            "No contrast "
            "part files found."
        )

    six = pd.concat(
        [
            pd.read_csv(
                f
            )
            for f
            in six_files
        ],
        ignore_index=True,
    )

    diffs = pd.concat(
        [
            pd.read_csv(
                f
            )
            for f
            in diff_files
        ],
        ignore_index=True,
    )

    six = six.sort_values(
        [
            "quantity",
            "subreddit_index",
        ]
    )

    diffs = diffs.sort_values(
        [
            "contrast",
            "subreddit_index",
        ]
    )

    six.to_csv(
        outdir
        /
        "h3_subreddit_six_quantities.csv",
        index=False,
    )

    diffs.to_csv(
        outdir
        /
        "h3_subreddit_three_differences.csv",
        index=False,
    )

    pooled_rows = []

    for hname, g in (
        diffs.groupby(
            "contrast",
            sort=False,
        )
    ):

        meta = reml_meta(
            g[
                "difference_estimate"
            ].to_numpy(),
            g[
                "bootstrap_se_difference"
            ].to_numpy(),
        )

        meta[
            "contrast"
        ] = hname

        meta[
            "description"
        ] = (
            THREE_CONTRASTS[
                hname
            ]["label"]
        )

        pooled_rows.append(
            meta
        )

    pooled = pd.DataFrame(
        pooled_rows
    )

    order = {
        "H3a": 0,
        "H3b": 1,
        "H3c": 2,
    }

    pooled[
        "_order"
    ] = pooled[
        "contrast"
    ].map(order)

    pooled = (
        pooled
        .sort_values(
            "_order"
        )
        .drop(
            columns="_order"
        )
    )

    pooled.to_csv(
        outdir
        /
        "h3_reml_three_differences.csv",
        index=False,
    )

    print(
        "\nThree pooled "
        "hierarchy-indicating contrasts:"
    )

    print(
        pooled.to_string(
            index=False
        )
    )


# =============================================================================
# MAIN
# =============================================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input",
        default=
            "data/sociolect_data.parquet",
    )

    parser.add_argument(
        "--outdir",
        default=
            "results/h3",
    )

    parser.add_argument(
        "--thread-col",
        default=
            "link_id_index",
    )

    parser.add_argument(
        "--n-boot",
        type=int,
        default=5000,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=20261113,
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=100,
    )

    parser.add_argument(
        "--subreddit",
        default=None,
    )

    parser.add_argument(
        "--array-index",
        type=int,
        default=None,
    )

    parser.add_argument(
        "--combine",
        action="store_true",
    )

    args = parser.parse_args()

    outdir = Path(
        args.outdir
    )

    (
        outdir
        /
        "parts_six"
    ).mkdir(
        parents=True,
        exist_ok=True,
    )

    (
        outdir
        /
        "parts_diff"
    ).mkdir(
        parents=True,
        exist_ok=True,
    )

    (
        outdir
        /
        "boot"
    ).mkdir(
        parents=True,
        exist_ok=True,
    )

    if args.combine:
        combine_results(
            outdir
        )
        return

    subreddits = (
        list_subreddits(
            args.input
        )
    )

    if (
        args.subreddit
        is not None
    ):

        selected = [
            (
                subreddits.index(
                    args.subreddit
                ),
                args.subreddit,
            )
        ]

    elif (
        args.array_index
        is not None
    ):

        if not (
            0
            <= args.array_index
            < len(subreddits)
        ):
            raise IndexError(
                "--array-index "
                "out of range."
            )

        selected = [
            (
                args.array_index,
                subreddits[
                    args.array_index
                ],
            )
        ]

    else:

        selected = list(
            enumerate(
                subreddits
            )
        )

    for (
        subreddit_index,
        subreddit,
    ) in selected:

        print(
            "\n"
            + "=" * 80
        )

        print(
            f"[{subreddit_index:03d}] "
            f"{subreddit}"
        )

        print(
            "=" * 80
        )

        raw = (
            load_one_subreddit(
                args.input,
                subreddit,
                args.thread_col,
            )
        )

        pairs = (
            build_reply_parent_pairs(
                raw,
                args.thread_col,
            )
        )

        if pairs.empty:
            print(
                "No valid "
                "reply-parent pairs; "
                "skipping."
            )
            continue

        threads, counts = (
            build_thread_counts(
                pairs
            )
        )

        print(
            f"Matched pairs: "
            f"{len(pairs):,}"
        )

        print(
            f"Threads: "
            f"{len(threads):,}"
        )

        print(
            "\nBasic dyadic "
            "pattern counts:"
        )

        print(
            pairs[
                "pair_code"
            ]
            .value_counts()
            .to_string()
        )

        (
            six_boot,
            diff_boot,
        ) = thread_bootstrap(
            counts,
            n_boot=args.n_boot,
            seed=(
                args.seed
                +
                subreddit_index
            ),
            batch_size=
                args.batch_size,
        )

        (
            six_summary,
            diff_summary,
        ) = summarize_one_subreddit(
            subreddit,
            subreddit_index,
            pairs,
            threads,
            counts,
            six_boot,
            diff_boot,
        )

        slug = safe_slug(
            subreddit
        )

        six_summary.to_csv(
            outdir
            /
            "parts_six"
            /
            (
                f"six_"
                f"{subreddit_index:03d}_"
                f"{slug}.csv"
            ),
            index=False,
        )

        diff_summary.to_csv(
            outdir
            /
            "parts_diff"
            /
            (
                f"diff_"
                f"{subreddit_index:03d}_"
                f"{slug}.csv"
            ),
            index=False,
        )

        # Save all bootstrap replicates.
        np.savez_compressed(
            outdir
            /
            "boot"
            /
            (
                f"boot_"
                f"{subreddit_index:03d}_"
                f"{slug}.npz"
            ),
            **{
                **{
                    f"six_{k}": v
                    for k, v
                    in six_boot.items()
                },
                **{
                    f"diff_{k}": v
                    for k, v
                    in diff_boot.items()
                },
            },
        )

        print(
            "\nSix bootstrap "
            "coordination quantities:"
        )

        print(
            six_summary[
                [
                    "description",
                    "estimate",
                    "bootstrap_se",
                    "ci_lower",
                    "ci_upper",
                ]
            ].to_string(
                index=False
            )
        )

        print(
            "\nThree bootstrap "
            "hierarchy contrasts:"
        )

        print(
            diff_summary[
                [
                    "contrast",
                    "description",
                    "difference_estimate",
                    "bootstrap_se_difference",
                    "difference_ci_lower",
                    "difference_ci_upper",
                ]
            ].to_string(
                index=False
            )
        )


if __name__ == "__main__":
    main()
