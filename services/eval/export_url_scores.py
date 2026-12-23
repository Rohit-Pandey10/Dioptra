"""Export per-email URL risk scores keyed by email/sample ID for the Phase 4 fusion harness.

Produces an aligned CSV with ``sample_id``, ``p_url``, ``m_url``, and per-URL score metadata.
Emails with no URLs or no parseable URLs emit ``m_url=0`` and ``p_url=NaN`` (no evidence),
matching ``services/eval/fusion_harness.py`` and ``core/schemas.py``.

Can also attach exported ``p_url``/``m_url`` columns onto an existing paired fusion CSV
strictly by ``sample_id`` (raising on missing or duplicate IDs — never silently joining).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from services.eval.fusion_harness import validate_dataset
from services.parser.mime_parser import extract_urls, parse_mime_email
from services.tier1_models.url_engine import LexicalURLEngine


def _parse_url_field(raw: Any) -> list[str]:
    """Decode a URL list cell from JSON, Python list, or delimited string."""
    if raw is None or (isinstance(raw, float) and np.isnan(raw)):
        return []
    if isinstance(raw, list):
        return [str(u) for u in raw if u is not None and str(u).strip()]
    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            return []
        if text.startswith("["):
            try:
                parsed = json.loads(text)
                if isinstance(parsed, list):
                    return [str(u) for u in parsed if u is not None and str(u).strip()]
            except json.JSONDecodeError:
                pass
        if "|" in text:
            return [part.strip() for part in text.split("|") if part.strip()]
        if ";" in text and "http" in text.lower():
            return [part.strip() for part in text.split(";") if part.strip()]
        return [text]
    return [str(raw)]


def _extract_row_urls(row: dict[str, Any], urls_col: str | None = None) -> list[str]:
    """Extract candidate URLs from an email record without making any network calls."""
    if urls_col and urls_col in row:
        return _parse_url_field(row[urls_col])

    for candidate in ("extracted_urls", "urls", "url"):
        if candidate in row and row[candidate] is not None:
            val = row[candidate]
            if not (isinstance(val, float) and np.isnan(val)):
                return _parse_url_field(val)

    raw_eml = row.get("raw_eml")
    if isinstance(raw_eml, str) and raw_eml.strip():
        return parse_mime_email(raw_eml).extracted_urls

    body_plain = row.get("body_plain")
    body_html = row.get("body_html")
    plain_str = body_plain if isinstance(body_plain, str) else ""
    html_str = body_html if isinstance(body_html, str) else None
    if plain_str or html_str:
        return extract_urls(plain_str, html_str)

    return []


def score_emails_dataframe(
    df: pd.DataFrame,
    engine: LexicalURLEngine,
    *,
    id_col: str = "sample_id",
    urls_col: str | None = None,
) -> pd.DataFrame:
    """Score every email row in a DataFrame and return a fusion-harness-compatible table.

    Args:
        df: Input DataFrame containing email IDs and either URLs or email body/MIME content.
        engine: Loaded ``LexicalURLEngine`` instance.
        id_col: Column name holding unique email/sample IDs.
        urls_col: Optional explicit column name containing URLs.

    Returns:
        DataFrame with ``sample_id``, optional ``campaign_id`` / ``label`` passthrough,
        ``p_url``, ``m_url``, ``n_urls_parsed``, ``top_url``, and ``url_scores_json``.
    """
    if id_col not in df.columns:
        raise ValueError(f"Input dataset is missing ID column: {id_col!r}")
    if df.empty:
        raise ValueError("Input dataset is empty.")
    if df[id_col].isna().any() or df[id_col].astype(str).str.strip().eq("").any():
        raise ValueError(f"ID column {id_col!r} contains null or empty values.")
    if df[id_col].duplicated().any():
        raise ValueError(f"ID column {id_col!r} must be unique (duplicate email IDs found).")

    has_campaign = "campaign_id" in df.columns
    has_label = "label" in df.columns

    out_rows: list[dict[str, Any]] = []
    for record in df.to_dict(orient="records"):
        sample_id = str(record[id_col])
        urls = _extract_row_urls(record, urls_col=urls_col)
        result = engine.score_urls(urls)

        row_out: dict[str, Any] = {"sample_id": sample_id}
        if has_campaign:
            row_out["campaign_id"] = record["campaign_id"]
        if has_label:
            row_out["label"] = record["label"]

        row_out["p_url"] = round(result.p_url, 6) if result.m_url == 1 and result.p_url is not None else np.nan
        row_out["m_url"] = int(result.m_url)
        row_out["n_urls_parsed"] = len(result.url_scores)
        row_out["top_url"] = result.top_url or ""
        row_out["url_scores_json"] = json.dumps(
            {u: round(s, 6) for u, s in result.url_scores.items()},
            ensure_ascii=True,
        )
        out_rows.append(row_out)

    return pd.DataFrame(out_rows)


def merge_url_scores_into_fusion_df(
    fusion_df: pd.DataFrame,
    url_scores_df: pd.DataFrame,
) -> pd.DataFrame:
    """Attach exported ``p_url`` and ``m_url`` scores onto a paired fusion table by ``sample_id``.

    Strictly rejects missing or duplicate ``sample_id`` values and validates the merged table
    using ``services.eval.fusion_harness.validate_dataset``.
    """
    for name, frame in (("fusion_df", fusion_df), ("url_scores_df", url_scores_df)):
        if "sample_id" not in frame.columns:
            raise ValueError(f"{name} is missing required 'sample_id' column.")
        if frame["sample_id"].isna().any() or frame["sample_id"].duplicated().any():
            raise ValueError(f"{name} must have non-null, unique 'sample_id' values.")

    if not {"p_url", "m_url"}.issubset(url_scores_df.columns):
        raise ValueError("url_scores_df must contain 'p_url' and 'm_url' columns.")

    fusion_ids = set(fusion_df["sample_id"].astype(str))
    url_ids = set(url_scores_df["sample_id"].astype(str))
    missing_ids = fusion_ids - url_ids
    if missing_ids:
        sample_missing = sorted(missing_ids)[:5]
        raise ValueError(
            f"Cannot merge URL scores: {len(missing_ids)} fusion sample_id(s) missing from "
            f"URL scores export (examples: {sample_missing})."
        )

    lookup = url_scores_df.assign(_sid=url_scores_df["sample_id"].astype(str)).set_index("_sid")
    merged = fusion_df.copy()
    sids = merged["sample_id"].astype(str)
    merged["p_url"] = sids.map(lookup["p_url"]).to_numpy(dtype=float)
    merged["m_url"] = sids.map(lookup["m_url"]).to_numpy(dtype=int)

    validate_dataset(merged)
    return merged


def _load_input_table(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix in (".jsonl", ".ndjson"):
        return pd.read_json(path, lines=True)
    if suffix == ".json":
        return pd.read_json(path)
    return pd.read_csv(path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Export per-email URL scores (p_url, m_url) keyed by sample_id for fusion_harness."
    )
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Input CSV/JSONL file containing email IDs and URLs or email content.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Output CSV path for exported URL scores.",
    )
    parser.add_argument(
        "--id-col",
        type=str,
        default="sample_id",
        help="Column name in input containing unique email/sample IDs (default: sample_id).",
    )
    parser.add_argument(
        "--urls-col",
        type=str,
        default=None,
        help="Optional explicit column name containing URLs.",
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=None,
        help="Optional custom path to saved LightGBM model file.",
    )
    parser.add_argument(
        "--merge-into",
        type=Path,
        default=None,
        help="Optional existing paired fusion CSV to update with p_url/m_url strictly by sample_id.",
    )
    args = parser.parse_args(argv)

    engine = LexicalURLEngine(model_path=args.model_path)
    input_df = _load_input_table(args.input)
    scores_df = score_emails_dataframe(
        input_df,
        engine,
        id_col=args.id_col,
        urls_col=args.urls_col,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.merge_into is not None:
        fusion_df = pd.read_csv(args.merge_into)
        merged_df = merge_url_scores_into_fusion_df(fusion_df, scores_df)
        merged_df.to_csv(args.output, index=False)
        n_present = int((merged_df["m_url"] == 1).sum())
        n_missing = int((merged_df["m_url"] == 0).sum())
        print(
            f"Merged URL scores into {args.output} "
            f"(rows={len(merged_df)}, m_url=1: {n_present}, no_evidence m_url=0: {n_missing})"
        )
    else:
        scores_df.to_csv(args.output, index=False)
        n_present = int((scores_df["m_url"] == 1).sum())
        n_missing = int((scores_df["m_url"] == 0).sum())
        print(
            f"Exported URL scores to {args.output} "
            f"(rows={len(scores_df)}, m_url=1: {n_present}, no_evidence m_url=0: {n_missing})"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

