"""A question about a run's attributes -> a filter over them.

Same split as ask.py: the language model only turns the sentence into a FIXED
JSON PLAN (conditions on named fields, an optional sort). It never sees the
features and never produces a number - the webapp applies the plan to the
run's own attributes and counts what matches, so every figure on screen comes
from the data. If Ollama is not running on this host, a rule parser handles
the common questions ("buildings taller than 10 m", "more than 2 floors in
ward 35", "largest 20 encroachments", "residential buildings in Gandhi Nagar").

The caller sends the schema - field names, whether each is a number, its range
and some of its values - so the plan can be checked against fields that exist.
"""
import json
import re
import urllib.request

import ask as _ask

OPS = ["=", "!=", ">", ">=", "<", "<=", "contains", "empty", "notempty"]

SYSTEM = """You turn a question about a table of mapped features into a JSON filter plan.
Reply with ONLY the JSON object, no prose, no markdown.

{"match":"all|any",
 "conditions":[{"field":"<one of the given field names>","op":"=|!=|>|>=|<|<=|contains|empty|notempty","value":"<number or text>"}],
 "sort":{"field":"<field name or empty>","order":"desc|asc"},
 "limit":0}

Rules:
- Use ONLY field names from the given schema, spelled exactly.
- Numbers go with numeric fields and > >= < <= = operators.
- For text fields use "=" when the value is one of the listed values, else "contains".
- "largest", "tallest", "top 10", "biggest" -> sort desc on that field, limit N (default 10).
- "smallest", "shortest" -> sort asc.
- If the question asks for everything, return no conditions.
- Areas are in square metres unless the field name says ha. 1 ha = 10000 m2."""


# words people use for a field, matched against the given field names
SYNONYMS = [
    (r"\b(tall|taller|tallest|high|higher|highest|height|heights)\b", ["height_m", "mean_height_m", "height_b_m", "height_t2_m"]),
    (r"\b(floor|floors|storey|storeys|story|stories|level|levels)\b", ["floors", "TFLOR", "storeys", "floors_b_est", "floors_t2_est"]),
    (r"\b(area|size|big|bigger|biggest|large|larger|largest|small|smaller|smallest|sq ?m|m2|square|hectare|hectares|ha)\b", ["area_m2", "area_ha", "area"]),
    (r"\b(long|longer|longest|length|short|shorter|shortest|km|kilomet\w*)\b", ["length_m", "RD_LEN", "length"]),
    (r"\b(wide|wider|widest|width|narrow|narrower|narrowest)\b", ["width_m", "width_measured_m", "CW_WD", "ROW_WD"]),
    (r"\b(ward|wards)\b", ["WARD_NO", "WARD_ID"]),
    (r"\b(confidence|confident|score)\b", ["confidence", "match_score"]),
    (r"\b(road name|street|on road)\b", ["ROAD_NAME", "RD_NAME"]),
    (r"\b(locality|area name|colony|neighbourhood|neighborhood)\b", ["LOCALITY"]),
]

GT = r"(?:more than|greater than|above|over|exceeding|bigger than|larger than|taller than|higher than|wider than|longer than|>)"
GE = r"(?:at least|minimum of|not less than|>=|or more|and above|and more)"
LT = r"(?:less than|below|under|smaller than|shorter than|lower than|narrower than|<)"
LE = r"(?:at most|maximum of|not more than|<=|or less|and below|or fewer)"
NUM = r"(-?\d+(?:\.\d+)?)"
UNIT = r"\s*(m2|sq\.? ?m|square met\w*|sqm|ha|hectares?|km|m|met\w*|floors?|storeys?|stories|%)?"


def _fields(schema):
    return {f["name"]: f for f in schema if isinstance(f, dict) and f.get("name")}


def _pick(fields, cands, numeric=None):
    for c in cands:
        if c in fields and (numeric is None or bool(fields[c].get("numeric")) == numeric):
            return c
    low = {k.lower(): k for k in fields}
    for c in cands:
        if c.lower() in low:
            k = low[c.lower()]
            if numeric is None or bool(fields[k].get("numeric")) == numeric:
                return k
    return None


def _field_for(text, fields, numeric=None):
    """The field a phrase talks about: synonyms first, then field names."""
    for pat, cands in SYNONYMS:
        if re.search(pat, text, re.I):
            k = _pick(fields, cands, numeric)
            if k:
                return k
    words = re.findall(r"[a-z]{3,}", text.lower())
    for name, f in fields.items():
        if numeric is not None and bool(f.get("numeric")) != numeric:
            continue
        parts = [p for p in re.split(r"[_\W]+", name.lower()) if len(p) >= 3]
        if parts and any(p in words for p in parts):
            return name
    return None


def _convert(field, value, unit):
    unit = (unit or "").lower()
    if field.lower().endswith("m2") and unit.startswith(("ha", "hect")):
        return value * 10000
    if field.lower().endswith("_ha") and (unit.startswith(("m2", "sq", "square"))):
        return value / 10000
    if field.lower().endswith("_m") and unit == "km":
        return value * 1000
    return value


def rules(q, schema):
    fields = _fields(schema)
    text = " " + q.strip() + " "
    conds = []
    used = set()

    # between A and B
    for m in re.finditer(r"between\s+" + NUM + UNIT + r"\s+and\s+" + NUM + UNIT, text, re.I):
        ctx = text[max(0, m.start() - 40):m.end() + 25]
        f = _field_for(ctx, fields, numeric=True)
        if f:
            a = _convert(f, float(m.group(1)), m.group(2) or m.group(4))
            b = _convert(f, float(m.group(3)), m.group(4))
            conds += [{"field": f, "op": ">=", "value": min(a, b)}, {"field": f, "op": "<=", "value": max(a, b)}]
            used.add(m.span())

    def scan(pattern, op, num_first=False):
        for m in re.finditer(pattern, text, re.I):
            if any(s[0] <= m.start() < s[1] for s in used):
                continue
            ctx = text[max(0, m.start() - 40):m.end() + 25]
            f = _field_for(ctx, fields, numeric=True)
            if not f:
                continue
            g = m.groups()
            val, unit = (g[0], g[1]) if num_first else (g[0], g[1])
            conds.append({"field": f, "op": op, "value": _convert(f, float(val), unit)})
            used.add(m.span())

    scan(GT + r"\s*(?:or equal to\s*)?" + NUM + UNIT, ">")
    scan(GE + r"\s*" + NUM + UNIT, ">=")
    scan(NUM + UNIT + r"\s*" + GE, ">=", num_first=True)
    scan(LT + r"\s*" + NUM + UNIT, "<")
    scan(LE + r"\s*" + NUM + UNIT, "<=")
    scan(NUM + UNIT + r"\s*" + LE, "<=", num_first=True)

    # "ward 35", "in ward 35"
    m = re.search(r"\bward\s*(?:no\.?|number)?\s*(\d{1,3})\b", text, re.I)
    if m:
        f = _pick(fields, ["WARD_NO"], True) or _pick(fields, ["WARD_ID"])
        if f:
            v = int(m.group(1))
            conds.append({"field": f, "op": "=", "value": v if fields[f].get("numeric") else
                          next((x for x in fields[f].get("values", []) if re.sub(r"\D", "", str(x)) == str(v)), str(v))})

    # exact "N floors" (no comparator)
    m = re.search(r"\b(\d{1,2})\s*(?:-|\s)?(?:floor|floors|storey|storeys|story|stories)\b", text, re.I)
    if m and not any(c["field"] in ("floors", "TFLOR", "storeys") for c in conds):
        f = _pick(fields, ["floors", "TFLOR", "storeys", "floors_b_est"], True)
        if f:
            conds.append({"field": f, "op": "=", "value": int(m.group(1))})

    # values of text fields named in the question ("residential", "demolished")
    ql = text.lower()
    for name, f in fields.items():
        if f.get("numeric"):
            continue
        for v in f.get("values") or []:
            s = str(v).strip()
            if len(s) < 4 or s.lower() in ("none", "null", "true", "false"):
                continue
            if re.search(r"(?<![a-z0-9])" + re.escape(s.lower()) + r"(?![a-z0-9])", ql):
                if not any(c["field"] == name for c in conds):
                    # "residential" names a value, but also part of others
                    # ("Individual Residential House"): match all of them.
                    wider = sum(1 for x in f.get("values") or [] if s.lower() in str(x).lower()) > 1
                    conds.append({"field": name, "op": "contains" if wider else "=", "value": v})
                break
    # a single word that is part of a text value ("residential" in
    # "Individual Residential House")
    if not any(not fields[c["field"]].get("numeric") for c in conds if c["field"] in fields):
        for w in re.findall(r"[a-z]{5,}", ql):
            if w in ("which", "where", "there", "their", "about", "buildings", "building", "roads",
                     "features", "taller", "larger", "bigger", "smaller", "show", "floors", "storeys",
                     "greater", "between", "within", "metres", "meters", "square", "hectares", "largest",
                     "tallest", "smallest", "highest", "longest", "widest", "count", "total"):
                continue
            for name, f in fields.items():
                if f.get("numeric"):
                    continue
                if any(w in str(v).lower() for v in (f.get("values") or [])):
                    conds.append({"field": name, "op": "contains", "value": w})
                    break
            else:
                continue
            break

    sort = {"field": "", "order": "desc"}
    limit = 0
    m = re.search(r"\b(largest|biggest|tallest|highest|longest|widest|top|most)\b(?:\s+(\d{1,4}))?", ql)
    m2 = re.search(r"\b(smallest|shortest|lowest|narrowest|least)\b(?:\s+(\d{1,4}))?", ql)
    mm = m or m2
    if mm:
        f = _field_for(mm.group(0) + " " + ql, fields, numeric=True)
        if f:
            sort = {"field": f, "order": "desc" if m else "asc"}
            n = mm.group(2) or (re.search(r"\b(?:top|first)\s+(\d{1,4})\b", ql) or [None, None])[1]
            limit = int(n) if n else 10
    return {"match": "all", "conditions": conds, "sort": sort, "limit": limit}


def _clean(plan, schema):
    fields = _fields(schema)
    out = {"match": "any" if str(plan.get("match", "")).lower() == "any" else "all",
           "conditions": [], "sort": {"field": "", "order": "desc"}, "limit": 0}
    for c in plan.get("conditions") or []:
        if not isinstance(c, dict):
            continue
        f = c.get("field")
        if f not in fields:
            k = {n.lower(): n for n in fields}.get(str(f).lower())
            if not k:
                continue
            f = k
        op = str(c.get("op", "=")).strip()
        op = {"==": "=", "<>": "!=", "≠": "!=", "≥": ">=", "≤": "<="}.get(op, op)
        if op not in OPS:
            continue
        v = c.get("value")
        if fields[f].get("numeric") and op not in ("contains", "empty", "notempty"):
            try:
                v = float(v)
            except (TypeError, ValueError):
                continue
        elif op not in ("empty", "notempty"):
            if v is None or str(v).strip() == "":
                continue
            v = str(v)
        out["conditions"].append({"field": f, "op": op, "value": v})
    s = plan.get("sort") or {}
    if isinstance(s, dict) and s.get("field") in fields:
        out["sort"] = {"field": s["field"], "order": "asc" if s.get("order") == "asc" else "desc"}
    try:
        out["limit"] = max(0, min(5000, int(plan.get("limit") or 0)))
    except (TypeError, ValueError):
        pass
    return out


def _chat(q, schema, timeout=90):
    lines = []
    for f in schema[:60]:
        if f.get("numeric"):
            lines.append("- %s (number, %s to %s)" % (f["name"], f.get("min"), f.get("max")))
        else:
            vals = ", ".join(str(v) for v in (f.get("values") or [])[:12])
            lines.append("- %s (text%s)" % (f["name"], "; values: " + vals if vals else ""))
    prompt = "Fields:\n" + "\n".join(lines) + "\n\nQuestion: " + q
    body = json.dumps({
        "model": _ask.MODEL, "format": "json", "stream": False,
        "options": {"temperature": 0, "seed": _ask.SEED, "num_ctx": _ask.NUM_CTX, "num_predict": 300},
        "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}],
    }).encode()
    req = urllib.request.Request(_ask.OLLAMA + "/api/chat", data=body,
                                 headers={"content-type": "application/json"})
    d = json.loads(urllib.request.urlopen(req, timeout=timeout).read())
    return json.loads((d.get("message") or {}).get("content") or "{}")


def explain(plan):
    words = {"=": "is", "!=": "is not", ">": "above", ">=": "at least", "<": "below", "<=": "at most",
             "contains": "contains", "empty": "is empty", "notempty": "has a value"}
    parts = []
    for c in plan["conditions"]:
        v = c.get("value")
        if isinstance(v, float) and v.is_integer():
            v = int(v)
        parts.append("%s %s%s" % (c["field"], words[c["op"]],
                                  "" if c["op"] in ("empty", "notempty") else " %s" % v))
    s = (" and " if plan["match"] == "all" else " or ").join(parts) or "every feature"
    if plan["sort"]["field"]:
        s += "; %s first by %s" % ("largest" if plan["sort"]["order"] == "desc" else "smallest",
                                   plan["sort"]["field"])
        if plan["limit"]:
            s += ", top %d" % plan["limit"]
    return s


def run(q, schema):
    schema = [f for f in (schema or []) if isinstance(f, dict) and f.get("name")]
    plan, source = None, "rules"
    if _ask.ollama_up():
        try:
            plan = _clean(_chat(q, schema), schema)
            source = "ollama"
            if not plan["conditions"] and not plan["sort"]["field"]:
                plan = None
        except Exception as e:                                # noqa: BLE001
            print("[ask/filter] model plan failed, using rules:", repr(e)[:160], flush=True)
            plan = None
    if plan is None:
        plan, source = _clean(rules(q, schema), schema), "rules"
    plan["source"] = source
    plan["explain"] = explain(plan)
    return plan
