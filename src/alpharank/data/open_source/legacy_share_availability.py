"""Keep SEC share availability evidence during the Legacy balance projection."""

from __future__ import annotations

import polars as pl

from alpharank.data.ingestion.storage import coerce_schema

_PERIOD_END = "_sec_period_end"
_FILED_ON = "_sec_filed_on"
_BALANCE_SHARES = "commonStockSharesOutstanding"
PROOF_COLUMNS = (_PERIOD_END, _FILED_ON)


def project_with_share_join_proof(
    frame: pl.DataFrame,
    selected_facts: pl.DataFrame,
    reference_schema: dict[str, pl.DataType],
) -> pl.DataFrame:
    """Prove one native period and the latest direct deposit for each projected row."""
    matching_metrics = selected_facts.filter(
        pl.col("legacy_metric").is_in(list(reference_schema)) & pl.col("value").is_not_null()
    ).with_columns(
        _as_date("selected_period_end").alias(_PERIOD_END),
        _as_date("selected_filing_date").alias(_FILED_ON),
    )
    proof = (
        matching_metrics.group_by("ticker", "date")
        .agg(
            pl.col(_PERIOD_END).first(),
            pl.col(_FILED_ON).max(),
            (
                (pl.col(_PERIOD_END).n_unique() == 1)
                & (pl.col(_FILED_ON) >= pl.col(_PERIOD_END)).fill_null(False).all()
                & pl.col("selected_source")
                .is_in(["sec_companyfacts", "sec_filing"])
                .fill_null(False)
                .all()
            ).alias("_has_sec_period_proof"),
        )
        .filter(pl.col("_has_sec_period_proof"))
        .drop("_has_sec_period_proof")
    )
    projected = frame.join(proof, on=["ticker", "date"], how="left", validate="1:1")
    return coerce_schema(projected, {**reference_schema, _PERIOD_END: pl.Date, _FILED_ON: pl.Date})


def merge_sec_balance_shares(
    *, balance_frame: pl.DataFrame, shares_frame: pl.DataFrame
) -> pl.DataFrame:
    if balance_frame.is_empty() or _BALANCE_SHARES not in balance_frame.columns:
        return balance_frame
    if not set(PROOF_COLUMNS).issubset(balance_frame.columns) or not set(PROOF_COLUMNS).issubset(
        shares_frame.columns
    ):
        return balance_frame.with_columns(pl.lit(None, dtype=pl.Float64).alias(_BALANCE_SHARES))

    same_period_shares = shares_frame.select(
        "ticker",
        _PERIOD_END,
        pl.col(_FILED_ON).alias("_sec_shares_filed_on"),
        pl.col("shares").cast(pl.Float64, strict=False).alias("_sec_shares"),
    ).filter(pl.col(_PERIOD_END).is_not_null())
    balance_date = _as_date("filing_date")
    available = pl.col(_FILED_ON).le(balance_date) & pl.col("_sec_shares_filed_on").le(balance_date)
    return (
        balance_frame.join(
            same_period_shares,
            on=["ticker", _PERIOD_END],
            how="left",
            validate="m:1",
            maintain_order="left",
        )
        .with_columns(pl.when(available).then(pl.col("_sec_shares")).alias(_BALANCE_SHARES))
        .drop("_sec_shares", "_sec_shares_filed_on")
    )


def _as_date(column: str) -> pl.Expr:
    return pl.col(column).cast(pl.String).str.to_date(format="%Y-%m-%d", strict=False)
