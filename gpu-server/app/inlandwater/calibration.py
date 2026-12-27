"""The calibration workbench: fit the retrieval to local field measurements.

This is the module that turns the problem statement's hardest requirement -
"establish a scientifically defensible relationship between remotely sensed
observations and available field/reference measurements" - from a claim into
a mechanism.

HOW IT WORKS
  A field measurement is matched to a satellite observation of the same water
  body within a tolerance window. Each match gives a pair: the NDCI the
  satellite saw, and the chlorophyll-a somebody measured. Enough pairs, and a
  quadratic can be refitted - the same functional form Mishra & Mishra used,
  with coefficients that belong to Gujarat's water rather than to the Gulf of
  Mexico's.

WHAT IT REFUSES TO DO
  Fit on too few points. A three-term quadratic through three points is an
  interpolation with an R-squared of exactly 1 and no predictive power
  whatsoever - the single most common way a remote-sensing paper fools
  itself. MIN_POINTS enforces a floor and the fit reports leave-one-out
  error, not just the in-sample R-squared, because in-sample R-squared on a
  small set is close to meaningless.

THE MATCH-UP WINDOW
  A satellite pass and a field visit are never simultaneous. Chlorophyll in a
  shallow tropical tank can change materially in a few days, so the window is
  a real source of error and is reported per match rather than averaged away.
"""
import math

MIN_POINTS = 8              # below this, no quadratic fit is offered
MIN_POINTS_LINEAR = 5       # a linear fit needs fewer, and is offered first
MAX_DAYS_APART = 3          # satellite pass to field visit
PREFERRED_DAYS_APART = 1


def match_pairs(field_records, observations, max_days=MAX_DAYS_APART):
    """Pair field measurements with satellite observations of the same body.

    `observations` is a list of stored observation rows carrying `date` and
    the NDCI median. Returns one entry per match, each carrying its own time
    separation so that a reader can weight or discard the loose ones.
    """
    import datetime as dt

    def parse(d):
        return dt.date.fromisoformat(str(d)[:10])

    by_body = {}
    for o in observations:
        by_body.setdefault(o.get("water_body_id"), []).append(o)

    pairs = []
    for f in field_records:
        if f.get("chl_a_mg_m3") is None:
            continue
        cands = by_body.get(f.get("water_body_id")) or []
        best, best_gap = None, None
        for o in cands:
            if o.get("ndci") is None:
                continue
            try:
                gap = abs((parse(o["date"]) - parse(f["date"])).days)
            except Exception:
                continue
            if gap <= max_days and (best_gap is None or gap < best_gap):
                best, best_gap = o, gap
        if best is not None:
            pairs.append({
                "water_body_id": f.get("water_body_id"),
                "field_date": f["date"],
                "satellite_date": best["date"],
                "days_apart": best_gap,
                "ndci": best["ndci"],
                "field_chl_a_mg_m3": f["chl_a_mg_m3"],
                "source": f.get("source"),
                "weight": 1.0 if best_gap <= PREFERRED_DAYS_APART else 0.5,
                "quality": ("same day or next" if best_gap <= 1
                            else "%d days apart - chlorophyll may have moved"
                                 % best_gap),
            })
    return pairs


def _polyfit(xs, ys, degree):
    """Least-squares polynomial fit without numpy's polyfit warnings.

    Normal equations on a small Vandermonde matrix; at degree 2 with tens of
    points this is numerically fine and avoids a dependency surprise.
    """
    import numpy as np
    X = np.vander(np.asarray(xs, dtype=float), degree + 1)
    y = np.asarray(ys, dtype=float)
    coeffs, *_ = np.linalg.lstsq(X, y, rcond=None)
    return [float(c) for c in coeffs]      # highest power first


def _evaluate(coeffs, x):
    out = 0.0
    for c in coeffs:
        out = out * x + c
    return out


def _metrics(coeffs, xs, ys):
    import numpy as np
    pred = np.array([_evaluate(coeffs, x) for x in xs])
    y = np.asarray(ys, dtype=float)
    ss_res = float(((y - pred) ** 2).sum())
    ss_tot = float(((y - y.mean()) ** 2).sum())
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else None
    rmse = math.sqrt(ss_res / len(y))
    bias = float((pred - y).mean())
    return {"r2": None if r2 is None else round(r2, 4),
            "rmse": round(rmse, 3), "bias": round(bias, 3)}


def _loo_rmse(xs, ys, degree):
    """Leave-one-out RMSE: the honest error for a small sample.

    In-sample R-squared on fifteen points with a quadratic is flattering and
    close to uninformative. Leave-one-out asks the only question that matters:
    how well does this fit predict a point it has not seen?
    """
    n = len(xs)
    if n <= degree + 1:
        return None
    errs = []
    for i in range(n):
        tx = xs[:i] + xs[i + 1:]
        ty = ys[:i] + ys[i + 1:]
        try:
            c = _polyfit(tx, ty, degree)
        except Exception:
            return None
        errs.append((_evaluate(c, xs[i]) - ys[i]) ** 2)
    return round(math.sqrt(sum(errs) / len(errs)), 3)


# The published coefficients, for comparison. Highest power first, to match
# the fit's own convention.
PUBLISHED = [212.61, 87.99, 13.55]


def fit(pairs, degree=None):
    """Fit chlorophyll-a against NDCI on the matched pairs.

    Returns the fit, its honest error, and a direct comparison against the
    published coefficients on the SAME points - which is the number that
    decides whether a local calibration is worth adopting. A local fit that
    does not beat the published one on leave-one-out error should not be
    adopted, and this says so outright.
    """
    xs = [p["ndci"] for p in pairs]
    ys = [p["field_chl_a_mg_m3"] for p in pairs]
    n = len(xs)

    if n < MIN_POINTS_LINEAR:
        return {
            "status": "insufficient",
            "n_points": n,
            "required": MIN_POINTS_LINEAR,
            "note": ("%d matched pairs. A fit needs at least %d for a linear "
                     "model and %d for the quadratic form the published model "
                     "uses. With fewer, the published coefficients remain in "
                     "force - which is the correct default, not a failure."
                     % (n, MIN_POINTS_LINEAR, MIN_POINTS)),
            "published_performance": _metrics(PUBLISHED, xs, ys) if n else None,
        }

    if degree is None:
        degree = 2 if n >= MIN_POINTS else 1

    coeffs = _polyfit(xs, ys, degree)
    m = _metrics(coeffs, xs, ys)
    loo = _loo_rmse(xs, ys, degree)
    pub = _metrics(PUBLISHED, xs, ys)
    pub_loo = None  # the published fit has no training set here; its in-sample
    # error IS its out-of-sample error on these points, which is the fair
    # comparison against the local fit's leave-one-out value.

    better = (loo is not None and loo < pub["rmse"])

    return {
        "status": "fitted",
        "n_points": n,
        "degree": degree,
        "coeffs": coeffs,
        "equation": _equation(coeffs),
        "in_sample": m,
        "leave_one_out_rmse": loo,
        "published_coeffs": PUBLISHED,
        "published_performance": pub,
        "beats_published": bool(better),
        "recommendation": (
            "ADOPT. The local fit predicts held-out points better than the "
            "published coefficients do on the same data (leave-one-out RMSE "
            "%.2f against %.2f mg/m3). Activating it replaces the published "
            "coefficients in every retrieval, and the provenance shown beside "
            "each number changes to say so." % (loo, pub["rmse"])
            if better else
            "DO NOT ADOPT YET. The local fit does not beat the published "
            "coefficients on held-out points%s. A fit that is better "
            "in-sample and worse out-of-sample is overfitted, which on a "
            "sample this size is the expected outcome. Collect more matched "
            "pairs." % ("" if loo is None else
                        " (leave-one-out RMSE %.2f against %.2f mg/m3)"
                        % (loo, pub["rmse"]))),
        "honesty_note": (
            "In-sample R-squared is reported because it is conventional, but "
            "the leave-one-out RMSE is the number to judge this on. A "
            "three-term quadratic through a handful of points will always "
            "show a high R-squared and may have no predictive power at all."),
        "time_separation": {
            "max_days": max((p["days_apart"] for p in pairs), default=None),
            "same_or_next_day": sum(1 for p in pairs if p["days_apart"] <= 1),
            "note": ("Field visits and satellite passes are never "
                     "simultaneous. Pairs more than a day apart carry real "
                     "error because chlorophyll in a shallow tank moves "
                     "quickly."),
        },
    }


def _equation(coeffs):
    terms = []
    d = len(coeffs) - 1
    for i, c in enumerate(coeffs):
        p = d - i
        if p == 0:
            terms.append("%.4f" % c)
        elif p == 1:
            terms.append("%.4f*NDCI" % c)
        else:
            terms.append("%.4f*NDCI^%d" % (c, p))
    return "chl_a = " + " + ".join(terms).replace("+ -", "- ")
