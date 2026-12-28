from __future__ import annotations

import base64
import gzip
import json
import re

import pytest

from alpharank.reporting.purchase_review import _attach_review, _render_review


def test_private_scenario_is_never_passed_through_to_site() -> None:
    day = "2026-03-10"
    row = {
        "ticker": "X",
        "prices": {day: 1.0},
        "close": 1.0,
        "n": 1234,
        "facts": {"periodEnd": "2025-12-31", "filed": "2026-03-01", "close": 1.0, "cost": 1234},
    }
    private = {"budget": 999}
    market = dict(
        date=day, rows=[row], windows=[], spy={}, fx=1, fxUrl="", policy="", scenario=private
    )
    for scenario in (None, private):
        html = _render_review(market, scenario)
        packed = re.findall(r'const PAYLOAD_GZIP_BASE64="([^"]+)"', html)
        parsed = json.loads(gzip.decompress(base64.b64decode(packed[0])))["purchase_review"]
        assert parsed.get("scenario") == scenario
        assert "n" not in parsed["rows"][0]
        assert "cost" not in parsed["rows"][0]["facts"]
    row["facts"]["filed"] = day
    with pytest.raises(ValueError, match="filing"):
        _render_review(market, None)


def test_attachment_keeps_historical_body_and_escapes_markup() -> None:
    original = 'old panels<script>const PAYLOAD_GZIP_BASE64="old"</script></body>'
    result = _attach_review("<body>" + original, '<script>alert("x")</script>')
    assert result.endswith(original)
    assert '<script>alert("x")' not in result
    with pytest.raises(ValueError, match="sealed"):
        _attach_review("<body></body>", "")
