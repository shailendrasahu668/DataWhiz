import hashlib
import json
import re
from typing import Dict, Any, List
from rapidfuzz import process, fuzz


# -------------------- SECURITY CONSTANTS --------------------

FORBIDDEN_IMPORTS = {
    "os", "sys", "subprocess", "socket", "pathlib",
    "shutil", "requests", "urllib", "builtins", "open"
}

FORBIDDEN_CALL_PATTERNS = [
    r"open\(",
    r"exec\(",
    r"eval\(",
    r"import\(",
    r"subprocess\.",
    r"socket\.",
    r"requests\."
]


# -------------------- UTILS --------------------

def hash_dict(d: Dict[str, Any]) -> str:
    """Generate a deterministic SHA256 hash for a dictionary."""
    return hashlib.sha256(
        json.dumps(d, sort_keys=True).encode()
    ).hexdigest()


def fuzzy_match_column(target: str, candidates: List[str]) -> str:
    """Return the closest matching column name from candidates, or target if no good match."""
    if not candidates:
        return target
    match, score, _ = process.extractOne(target, candidates, scorer=fuzz.WRatio)
    return match if score >= 60 else target


def fuzzy_map_values(values: List[str], candidates: List[str]) -> List[str]:
    """Fuzzy map a list of values to the closest candidates."""
    out = []
    for v in values:
        m, score, _ = process.extractOne(v, candidates, scorer=fuzz.WRatio)
        out.append(m if score >= 60 else v)
    return out


def dangerous_code_present(code: str) -> bool:
    """
    Cheap check for dangerous code patterns.
    NOTE: For production, replace with AST parsing + whitelist.
    """
    low = code.lower()

    # Check forbidden imports
    for imp in FORBIDDEN_IMPORTS:
        if f"import {imp}" in low or f"from {imp} import" in low:
            return True

    # Check forbidden calls
    for pat in FORBIDDEN_CALL_PATTERNS:
        if re.search(pat, code, re.IGNORECASE):
            return True

    return False


def trim_text(s: str, limit: int = 1200) -> str:
    """Trim text to a maximum length with ellipsis."""
    return s if len(s) <= limit else s[:limit] + "..."


def fuzzy_match_column_with_score(target: str, candidates: List[str]) -> Dict[str, Any]:
    """Return best fuzzy column match with confidence score and top candidates."""
    if not candidates:
        return {"target": target, "best": target, "score": 0.0, "candidates": []}
    results = process.extract(target, candidates, scorer=fuzz.WRatio, limit=min(5, len(candidates)))
    top = [{"name": str(name), "score": float(score)/100.0} for name, score, _ in results]
    best = top[0] if top else {"name": target, "score": 0.0}
    return {"target": target, "best": best["name"], "score": float(best["score"]), "candidates": top}
