from __future__ import annotations

from pathlib import Path

import polars as pl
from _legacy_export_support import _write_minimal_legacy_reference

from alpharank.data.open_source.legacy_export import export_legacy_compatible_fundamental_outputs


def test_strict_sec_export_uses_only_outstanding_shares(tmp_path: Path) -> None:
    reference_dir = tmp_path / "reference"
    reference_dir.mkdir()
    _write_minimal_legacy_reference(reference_dir, ticker="AAPL.US", code="AAPL", name="Apple")
    financials = pl.DataFrame(
        {
            "ticker": ["AAPL.US"] * 5,
            "statement": ["balance_sheet", "balance_sheet", "shares", "shares", "shares"],
            "metric": [
                "total_assets",
                "total_assets",
                "outstanding_shares",
                "weighted_average_diluted_shares",
                "weighted_average_diluted_shares",
            ],
            "date": ["2024-03-31", "2024-06-30", "2024-03-31", "2024-03-31", "2024-06-30"],
            "filing_date": ["2024-04-25", "2024-07-25", "2024-04-25", "2024-04-25", "2024-07-25"],
            "value": [500.0, 550.0, 935_062_000.0, 944_893_000.0, 950_000_000.0],
            "source": [
                "sec_filing",
                "sec_filing",
                "sec_filing",
                "sec_companyfacts",
                "sec_companyfacts",
            ],
            "source_priority": [1, 1, 2, 1, 1],
        }
    )

    def export_to(output_dir: Path, *, outstanding_shares_only: bool) -> dict[str, Path]:
        return export_legacy_compatible_fundamental_outputs(
            general_reference=pl.DataFrame(),
            consolidated_financials=financials,
            consolidated_lineage=financials,
            earnings_frame=pl.DataFrame(),
            reference_data_dir=reference_dir,
            output_dir=output_dir,
            align_shares_with_earnings_semantics=False,
            outstanding_shares_only=outstanding_shares_only,
        )

    strict = export_to(tmp_path / "strict", outstanding_shares_only=True)
    hybrid = export_to(tmp_path / "hybrid", outstanding_shares_only=False)
    assert pl.read_parquet(strict["US_share.parquet"])["shares"].to_list() == [935_062_000.0]
    assert pl.read_parquet(hybrid["US_share.parquet"])["shares"].to_list() == [
        944_893_000.0,
        950_000_000.0,
    ]
    strict_balance = pl.read_parquet(strict["US_Balance_sheet.parquet"])
    hybrid_balance = pl.read_parquet(hybrid["US_Balance_sheet.parquet"])
    assert strict_balance["commonStockSharesOutstanding"].to_list() == [935_062_000.0, None]
    assert hybrid_balance["commonStockSharesOutstanding"].to_list() == [
        944_893_000.0,
        950_000_000.0,
    ]
    assert strict_balance.drop("commonStockSharesOutstanding").equals(
        hybrid_balance.drop("commonStockSharesOutstanding")
    )
