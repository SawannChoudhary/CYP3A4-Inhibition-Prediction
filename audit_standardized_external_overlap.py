#!/usr/bin/env python
"""Audit potential chemical-identity overlap between PubChem AID 1919971
and the Veith CYP3A4 benchmark using multiple RDKit representations.

This is an overlap-screening tool only. It does not alter model inputs,
assign new bioactivity labels, remove records automatically, or run predictions.

Representations compared:
1. Raw canonical isomeric SMILES (reproduce the existing exact-match audit).
2. Standardized parent fragment, retaining stereochemistry.
3. Standardized parent connectivity, ignoring stereochemistry.
4. Canonical tautomer of standardized parent, retaining stereochemistry.
5. Canonical tautomer connectivity, ignoring stereochemistry.

Potential matches beyond raw exact matches are flagged for manual review.
"""

from __future__ import annotations

import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import pandas as pd
from rdkit import Chem
from rdkit.Chem.MolStandardize import rdMolStandardize

ROOT = Path(__file__).resolve().parent
CURATION_DIR = ROOT / "results" / "external_validation" / "pubchem_AID_1919971_curation"
CANDIDATE_PATH = CURATION_DIR / "pubchem_AID_1919971_structure_resolved_candidates.csv"
VEITH_PATH = ROOT / "data" / "raw" / "CYP3A4_Veith.csv"
OUT_DIR = CURATION_DIR / "standardized_overlap_audit"

PUBCHEM_SMILES_COL = "PUBCHEM_EXT_DATASOURCE_SMILES"


def safe_smiles(value: Any, *, isomeric: bool = True) -> str | None:
    if value is None or pd.isna(value):
        return None
    text = str(value).strip()
    if not text:
        return None
    mol = Chem.MolFromSmiles(text)
    if mol is None:
        return None
    return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=isomeric)


def make_keys(value: Any) -> dict[str, Any]:
    """Create raw, parent and tautomer keys; report whether parent changed."""
    result: dict[str, Any] = {
        "raw_canonical_isomeric": None,
        "parent_canonical_isomeric": None,
        "parent_canonical_no_stereo": None,
        "tautomer_canonical_isomeric": None,
        "tautomer_canonical_no_stereo": None,
        "fragment_count": None,
        "parent_changed": None,
        "standardization_error": "",
    }
    if value is None or pd.isna(value) or not str(value).strip():
        result["standardization_error"] = "missing_smiles"
        return result

    mol = Chem.MolFromSmiles(str(value).strip())
    if mol is None:
        result["standardization_error"] = "invalid_smiles"
        return result

    try:
        raw_key = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
        result["raw_canonical_isomeric"] = raw_key
        result["fragment_count"] = len(Chem.GetMolFrags(mol))

        # RDKit's standard parent workflow: cleanup followed by largest-fragment
        # selection and charge normalization. This is used only for identity audit.
        cleaned = rdMolStandardize.Cleanup(mol)
        parent = rdMolStandardize.FragmentParent(cleaned)
        parent = rdMolStandardize.Uncharger().uncharge(parent)
        Chem.SanitizeMol(parent)

        parent_iso = Chem.MolToSmiles(parent, canonical=True, isomericSmiles=True)
        parent_no_stereo = Chem.MolToSmiles(parent, canonical=True, isomericSmiles=False)
        result["parent_canonical_isomeric"] = parent_iso
        result["parent_canonical_no_stereo"] = parent_no_stereo
        result["parent_changed"] = parent_iso != raw_key

        enumerator = rdMolStandardize.TautomerEnumerator()
        tautomer = enumerator.Canonicalize(parent)
        Chem.SanitizeMol(tautomer)
        result["tautomer_canonical_isomeric"] = Chem.MolToSmiles(
            tautomer, canonical=True, isomericSmiles=True
        )
        result["tautomer_canonical_no_stereo"] = Chem.MolToSmiles(
            tautomer, canonical=True, isomericSmiles=False
        )
    except Exception as exc:  # preserve row and make the failure visible
        result["standardization_error"] = f"{type(exc).__name__}: {exc}"
    return result


def build_index(df: pd.DataFrame, key_col: str, source_col: str, label_col: str,
                smiles_col: str) -> dict[str, list[dict[str, Any]]]:
    index: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in df.to_dict("records"):
        key = row.get(key_col)
        if not key:
            continue
        label = row.get(label_col)
        index[str(key)].append({
            "source_index": int(row[source_col]),
            "label": int(label) if pd.notna(label) and str(label).strip() != "" else None,
            "smiles": row.get(smiles_col, ""),
        })
    return index


def serialise_hits(hits: list[dict[str, Any]]) -> tuple[str, str, str]:
    if not hits:
        return "", "", ""
    indices = ";".join(str(x["source_index"]) for x in hits)
    labels = ";".join("NA" if x["label"] is None else str(x["label"]) for x in hits)
    smiles = ";".join(str(x["smiles"]) for x in hits)
    return indices, labels, smiles


def main() -> int:
    if not CANDIDATE_PATH.exists():
        raise FileNotFoundError(f"Run curate_pubchem_external.py first: {CANDIDATE_PATH}")
    if not VEITH_PATH.exists():
        raise FileNotFoundError(f"Veith raw dataset not found: {VEITH_PATH}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    external = pd.read_csv(CANDIDATE_PATH, dtype=str, low_memory=False)
    veith = pd.read_csv(VEITH_PATH)
    required_external = {"PUBCHEM_SID", "PUBCHEM_CID", PUBCHEM_SMILES_COL, "paper_binary_label"}
    required_veith = {"SMILES", "Y"}
    missing_external = sorted(required_external - set(external.columns))
    missing_veith = sorted(required_veith - set(veith.columns))
    if missing_external:
        raise ValueError(f"Candidate file missing columns: {missing_external}")
    if missing_veith:
        raise ValueError(f"Veith file missing columns: {missing_veith}")

    # Source index follows the zero-based row order used by project scripts.
    veith = veith.copy()
    veith["source_index"] = range(len(veith))
    veith["Y"] = pd.to_numeric(veith["Y"], errors="coerce")

    print("Generating standardized identities for external and Veith structures...")
    ext_keys = pd.DataFrame(
        [make_keys(s) for s in external[PUBCHEM_SMILES_COL]], index=external.index
    )
    vei_keys = pd.DataFrame(
        [make_keys(s) for s in veith["SMILES"]], index=veith.index
    )
    external_audit = pd.concat([external.reset_index(drop=True), ext_keys.reset_index(drop=True)], axis=1)
    veith_audit = pd.concat([veith.reset_index(drop=True), vei_keys.reset_index(drop=True)], axis=1)

    # The raw exact-key count should reproduce the earlier 8-overlap result.
    # Build separate lookup maps for progressively more inclusive identity checks.
    representations = [
        ("raw_exact", "raw_canonical_isomeric"),
        ("parent_exact", "parent_canonical_isomeric"),
        ("parent_connectivity", "parent_canonical_no_stereo"),
        ("tautomer_exact", "tautomer_canonical_isomeric"),
        ("tautomer_connectivity", "tautomer_canonical_no_stereo"),
    ]

    for match_name, key_col in representations:
        idx = build_index(veith_audit, key_col, "source_index", "Y", "SMILES")
        hit_indices: list[str] = []
        hit_labels: list[str] = []
        hit_smiles: list[str] = []
        hit_flags: list[bool] = []
        for key in external_audit[key_col]:
            hits = idx.get(str(key), []) if pd.notna(key) and key else []
            i, l, s = serialise_hits(hits)
            hit_indices.append(i)
            hit_labels.append(l)
            hit_smiles.append(s)
            hit_flags.append(bool(hits))
        external_audit[f"{match_name}_overlap"] = hit_flags
        external_audit[f"{match_name}_veith_indices"] = hit_indices
        external_audit[f"{match_name}_veith_labels"] = hit_labels
        external_audit[f"{match_name}_veith_smiles"] = hit_smiles

    # Flag any possible identity match. Connectivity-only matches can include
    # stereoisomers, so they are deliberately labelled for manual review.
    external_audit["any_parent_or_tautomer_match"] = external_audit[
        ["parent_exact_overlap", "tautomer_exact_overlap"]
    ].any(axis=1)
    external_audit["stereo_only_or_connectivity_match"] = external_audit[
        ["parent_connectivity_overlap", "tautomer_connectivity_overlap"]
    ].any(axis=1) & ~external_audit["any_parent_or_tautomer_match"]
    external_audit["manual_review_required"] = (
        external_audit["any_parent_or_tautomer_match"]
        | external_audit["stereo_only_or_connectivity_match"]
        | external_audit["parent_changed"].fillna(False)
        | external_audit["fragment_count"].fillna(0).astype(int).gt(1)
        | external_audit["standardization_error"].ne("")
    )

    external_audit.to_csv(OUT_DIR / "external_candidates_standardization_audit.csv", index=False)
    review = external_audit.loc[external_audit["manual_review_required"]].copy()
    review.to_csv(OUT_DIR / "potential_overlap_manual_review.csv", index=False)
    # A provisional clean set excludes all records that need review for any
    # identity match, parent change, multi-fragment structure, or standardization error.
    clean_candidates = external_audit.loc[
        ~external_audit["manual_review_required"]
    ].copy()
    clean_candidates.to_csv(OUT_DIR / "no_detected_parent_tautomer_or_connectivity_overlap.csv", index=False)

    # Count unique external records in each category. These are overlapping sets,
    # so counts must not be added together.
    counts = {
        name: int(external_audit[f"{name}_overlap"].sum())
        for name, _ in representations
    }
    summary_lines = [
        "PubChem AID 1919971 standardized structure-overlap audit",
        "=========================================================",
        f"External structure-resolved records: {len(external_audit)}",
        f"Veith benchmark records inspected: {len(veith_audit)}",
        f"Raw exact canonical isomeric SMILES matches: {counts['raw_exact']}",
        f"Standardized parent matches (stereo retained): {counts['parent_exact']}",
        f"Standardized parent connectivity matches (stereo ignored): {counts['parent_connectivity']}",
        f"Canonical tautomer matches (stereo retained): {counts['tautomer_exact']}",
        f"Canonical tautomer connectivity matches (stereo ignored): {counts['tautomer_connectivity']}",
        f"Any parent/tautomer identity match: {int(external_audit['any_parent_or_tautomer_match'].sum())}",
        f"Connectivity-only possible stereochemical matches: {int(external_audit['stereo_only_or_connectivity_match'].sum())}",
        f"Records requiring manual review: {int(external_audit['manual_review_required'].sum())}",
        f"Records with standardization errors: {int(external_audit['standardization_error'].ne('').sum())}",
        f"Records with multiple fragments in input: {int(external_audit['fragment_count'].fillna(0).astype(int).gt(1).sum())}",
        f"Records whose standardized parent differs from raw canonical structure: {int(external_audit['parent_changed'].fillna(False).sum())}",
        f"Records with no detected parent/tautomer/connectivity match: {len(clean_candidates)}",
        "",
        "Interpretation:",
        "- Match categories overlap and must not be summed.",
        "- Parent/tautomer matches are identity-level overlap candidates for exclusion.",
        "- Connectivity-only matches may be stereoisomers and require manual review.",
        "- Multi-fragment records and parent changes require chemical review.",
        "- This audit does not run predictions or lock the external cohort.",
    ]
    (OUT_DIR / "standardized_overlap_summary.txt").write_text(
        "\n".join(summary_lines) + "\n", encoding="utf-8"
    )

    print("\nStandardized overlap audit")
    print("=" * 32)
    print(f"External structure-resolved records: {len(external_audit)}")
    print(f"Veith benchmark records inspected: {len(veith_audit)}")
    print(f"Raw exact canonical isomeric SMILES matches: {counts['raw_exact']}")
    print(f"Standardized parent matches (stereo retained): {counts['parent_exact']}")
    print(f"Standardized parent connectivity matches (stereo ignored): {counts['parent_connectivity']}")
    print(f"Canonical tautomer matches (stereo retained): {counts['tautomer_exact']}")
    print(f"Canonical tautomer connectivity matches (stereo ignored): {counts['tautomer_connectivity']}")
    print(f"Any parent/tautomer identity match: {int(external_audit['any_parent_or_tautomer_match'].sum())}")
    print(f"Connectivity-only possible stereochemical matches: {int(external_audit['stereo_only_or_connectivity_match'].sum())}")
    print(f"Records requiring manual review: {int(external_audit['manual_review_required'].sum())}")
    print(f"Records with standardization errors: {int(external_audit['standardization_error'].ne('').sum())}")
    print(f"Records with multiple input fragments: {int(external_audit['fragment_count'].fillna(0).astype(int).gt(1).sum())}")
    print(f"Records with no detected potential overlap: {len(clean_candidates)}")
    print(f"\nOutputs: {OUT_DIR.relative_to(ROOT)}")
    print("No structures were automatically removed. No model predictions were run.")

    raw_count = counts["raw_exact"]
    if raw_count != 8:
        print(f"WARNING: raw exact match count ({raw_count}) differs from prior audit (8). Reconcile before proceeding.")
    if external_audit["standardization_error"].ne("").any():
        print("WARNING: resolve standardization errors before final cohort selection.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
