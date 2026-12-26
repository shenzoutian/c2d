"""Post-inference comparison with reviewed, partial Starrydata digitizations."""

from collections import Counter, defaultdict
import math
import re
import unicodedata

import numpy as np
from scipy.spatial.distance import cdist

from .parent_quality import _finite, _match

LEVELS = (2, 5, 10)
# Names are compared to the observed axis TITLE. Units alone do not identify a quantity.
QUANTITIES = {
    "temperature": ["temperature", "temp", "T"],
    "temperature difference": ["temperature difference", "delta T", "ΔT"],
    "inverse temperature": ["inverse temperature", "1000/T", "1/T"],
    "magnetic field strength (h)": ["magnetic field", "field strength", "field", "H"],
    "magnetic field": ["magnetic field", "field", "H", "B", "μ0H"],
    "cycle number": ["cycle number", "cycle", "cycles"],
    "hot-press tenperature": ["hot pressing temperature", "hot press temperature"],
    "electrical resistivity": ["electrical resistivity", "resistivity", "ρ", "rho"],
    "hall resistivity": ["hall resistivity", "ρxy", "rho_xy"],
    "resistivity change": ["resistivity change", "delta rho", "Δρ"],
    "electrical conductivity": ["electrical conductivity", "conductivity", "σ"],
    "seebeck coefficient": ["seebeck coefficient", "thermopower", "S", "α"],
    "thermopower": ["thermopower", "seebeck coefficient", "S", "α"],
    "lattice thermal conductivity": ["lattice thermal conductivity", "κlat", "κl"],
    "thermal conductivity": ["thermal conductivity", "κ"],
    "power factor": ["power factor", "PF", "S2σ"],
    "zt": ["ZT", "figure of merit"],
    "magnetization_per_weight": ["magnetization", "magnetisation", "M"],
    "magnetization_per_volume": ["magnetization", "magnetisation", "M"],
    "magnetization": ["magnetization", "magnetisation", "M", "I"],
    "dielectric permittivity (ε’)": ["permittivity", "dielectric constant", "ε'"],
    "dielectric loss (ε’’)": ["ε''", "imaginary permittivity"],
    "dielectric loss (tanδ)": ["dielectric loss", "tanδ", "loss tangent"],
    "charge capacity": ["charge capacity", "specific capacity", "capacity"],
    "discharge capacity": ["discharge capacity", "specific capacity", "capacity"],
    "coulombic efficiency": ["coulombic efficiency", "coulombic efficiency (ce)", "CE"],
    "voltage": ["voltage", "potential", "V"],
    "carrier concentration": ["carrier concentration", "carrier density", "n"],
    "hall coefficient": ["hall coefficient", "RH"],
    "pressure": ["pressure", "hydrostatic pressure", "P"],
    "stress": ["stress", "engineering stress", "true stress", "tensile stress"],
    "strain": ["strain", "engineering strain", "true strain"],
    "wavelength": ["wavelength", "λ", "lambda"],
    "wavenumber": ["wavenumber", "raman shift", "wave number"],
    "photon energy": ["photon energy", "binding energy", "energy", "hv", "hν"],
    "energy": ["energy", "free energy", "enthalpy", "activation energy", "E"],
    "frequency": ["frequency", "freq", "f"],
    "time": ["time", "duration", "elapsed time", "t"],
    "concentration": ["concentration", "molarity", "c"],
    "current": ["current", "electric current", "I"],
    "current density": ["current density", "J", "j"],
    "specific capacitance": ["specific capacitance", "capacitance", "Cs"],
    "energy density": ["energy density", "specific energy"],
    "power density": ["power density", "specific power"],
    "power": ["power", "output power"],
    "mass": ["mass", "weight", "m"],
    "length": ["length", "thickness", "distance", "displacement", "depth", "d", "L"],
}
DIMENSIONLESS = {
    "zt",
    "cycle number",
    "dielectric permittivity (ε’)",
    "dielectric loss (tanδ)",
    "dielectric loss (ε’’)",
    "strain",
}
UNIT_SPELLINGS = [
    ("k", "kelvin", "k temperature difference"),
    ("°c", "degc", "degreec", "celsius"),
    ("cycle", "cycles"),
    ("uv/k", "uvk-1"),
    ("mv/k", "mvk-1"),
    ("v/k", "vk-1"),
    ("koe", "kilooersted"),
    ("oe", "oersted"),
    ("%", "percent"),
    ("1", "dimensionless", "dimensionlesszt", "a.u.dimensionless"),
    ("w/mk", "w/(mk)", "wm-1k-1", "w/m/k"),
    ("uw/cmk2", "uw/(cmk2)", "uwcm-1k-2", "uw/cm/k2"),
    ("uw/mk2", "uw/(mk2)", "uwm-1k-2", "uw/m/k2"),
    ("emu/cc", "emu/cm3", "emucm-3"),
    ("emu/g", "emug-1"),
    ("s/cm", "scm-1"),
    ("s/m", "sm-1"),
    ("mah/g", "mahg-1"),
    ("cm-3", "1/cm3"),
    ("1000/k", "103/k"),
    ("cm-1", "1/cm"),
    ("mol/l", "moll-1", "molar"),
    ("mmol/l", "mmoll-1"),
    ("umol/l", "umoll-1"),
    ("ma/cm2", "macm-2"),
    ("a/cm2", "acm-2"),
    ("a/g", "ag-1"),
    ("f/g", "fg-1"),
    ("wh/kg", "whkg-1"),
    ("w/kg", "wkg-1"),
    ("j/mol", "jmol-1"),
    ("kj/mol", "kjmol-1"),
    ("angstrom", "å", "angstroms"),
    ("s", "sec", "second", "seconds"),
    ("min", "mins", "minute", "minutes"),
    ("h", "hr", "hrs", "hour", "hours"),
]


def _unicode(value):
    text = unicodedata.normalize("NFKC", str(value or ""))
    return text.replace("−", "-").replace("–", "-").replace("′", "'").replace("’", "'").replace("μ", "µ")


def _unit(value):
    # SI prefix case is significant (MA/m != mA/m). Known capital letters
    # denoting units are normalized after protecting mega- prefixes.
    text = _unicode(value)
    exact = re.sub(r"\s+", " ", text).strip()
    # Protect case-sensitive SI prefixes before matching spelling aliases.
    # Covers MV/mV, MW/mW, MAh/mAh and compound units such as S/m vs MS/m.
    large = {
        "M": "mega",
        "G": "giga",
        "T": "tera",
        "P": "peta",
        "E": "exa",
        "Z": "zetta",
        "Y": "yotta",
        "R": "ronna",
        "Q": "quetta",
    }
    text = re.sub(
        r"(?<![a-zA-Z])([MGTPEZYRQ])(?=(?:A|V|W|Pa|S|Ω|Ω|ohm|Hz|J|g|m|N|F|K|T|H|C|L|s|eV|mol))",
        lambda m: large[m[1]],
        text,
    )
    text = text.casefold().replace("μ", "u").replace("µ", "u").replace("micro", "u").replace("milli", "m")
    text = text.replace("ω", "ohm").replace("·", "").replace("×", "").replace("*", "")
    text = re.sub(r"\^?\(([-+]?\d+)\)", r"\1", text)
    text = re.sub(r"[\s^_{}\\]", "", text)
    for group in UNIT_SPELLINGS:
        if text in group:
            return group[0]
    # Unlisted physical units must have the same literal spelling. This
    # also preserves case for unsupported or newly introduced SI prefixes.
    plain = re.sub(r"^10[+-]?\d+(?=[a-z°%])", "", text)
    known = plain in UNITS or plain in {"t", "pm"} or any(plain in g for g in UNIT_SPELLINGS)
    return text if not text or known else "literal:" + exact


def _title(value):
    text = _unicode(value).casefold().replace("_", "").replace("µ", "μ")
    return re.sub(r"\s+", " ", text).strip()


def _quantity(prop, title):
    title = _title(title)
    if not title:
        return False
    if prop == "temperature" and any(
        k in title for k in ("inverse", "δt", "delta t", "difference", "1/t", "1000/t")
    ):
        return False
    if prop == "electrical resistivity" and any(k in title for k in ("hall", "change", "δρ", "ρxy")):
        return False
    if prop == "thermal conductivity" and "lattice" in title:
        return False
    if prop == "electrical conductivity" and "thermal" in title:
        return False
    if (
        prop == "charge capacity"
        and "discharge" in title
        or prop == "discharge capacity"
        and "charge capacity" in title
        and "discharge" not in title
    ):
        return False
    # Single-symbol quantities must be the title outside its trailing unit.
    head = re.split(r"[\[(]", title)[0].strip()
    for alias in QUANTITIES.get(prop, [prop]):
        alias = _title(alias)
        if head == alias or title == alias:
            return True
        if len(alias) > 2 and re.search(r"(?<!\w)" + re.escape(alias) + r"(?!\w)", title):
            return True
    return False


# Coefficients into a common physical unit. Comparisons never infer a
# factor from predicted values, sampled extents, or goodness of fit.
UNITS = {
    "k": ("temperature", 1, 0),
    "°c": ("temperature", 1, 273.15),
    "ohmm": ("resistivity", 1, 0),
    "ohmcm": ("resistivity", 1e-2, 0),
    "mohmcm": ("resistivity", 1e-5, 0),
    "uohmcm": ("resistivity", 1e-8, 0),
    "uohmm": ("resistivity", 1e-6, 0),
    "s/m": ("conductivity", 1, 0),
    "s/cm": ("conductivity", 100, 0),
    "v/k": ("thermopower", 1, 0),
    "uv/k": ("thermopower", 1e-6, 0),
    "mv/k": ("thermopower", 1e-3, 0),
    "oe": ("oersted", 1, 0),
    "koe": ("oersted", 1000, 0),
    "a/m": ("H", 1, 0),
    "ka/m": ("H", 1e3, 0),
    "megaa/m": ("H", 1e6, 0),
    "v": ("voltage", 1, 0),
    "mv": ("voltage", 0.001, 0),
    "uw/mk2": ("power_factor", 1e-6, 0),
    "uw/cmk2": ("power_factor", 1e-4, 0),
    "%": ("fraction", 0.01, 0),
    "1": ("fraction", 1, 0),
    "pa": ("pressure", 1.0, 0),
    "kpa": ("pressure", 1e3, 0),
    "megapa": ("pressure", 1e6, 0),
    "gigapa": ("pressure", 1e9, 0),
    "bar": ("pressure", 1e5, 0),
    "mbar": ("pressure", 1e2, 0),
    "atm": ("pressure", 101325.0, 0),
    "m": ("length", 1.0, 0),
    "cm": ("length", 1e-2, 0),
    "mm": ("length", 1e-3, 0),
    "um": ("length", 1e-6, 0),
    "nm": ("length", 1e-9, 0),
    "angstrom": ("length", 1e-10, 0),
    "hz": ("frequency", 1.0, 0),
    "khz": ("frequency", 1e3, 0),
    "megahz": ("frequency", 1e6, 0),
    "gigahz": ("frequency", 1e9, 0),
    "terahz": ("frequency", 1e12, 0),
    "fs": ("time", 1e-15, 0),
    "ps": ("time", 1e-12, 0),
    "ns": ("time", 1e-9, 0),
    "us": ("time", 1e-6, 0),
    "ms": ("time", 1e-3, 0),
    "s": ("time", 1.0, 0),
    "min": ("time", 60.0, 0),
    "h": ("time", 3600.0, 0),
    "j": ("energy", 1.0, 0),
    "kj": ("energy", 1e3, 0),
    "ev": ("energy", 1.602176634e-19, 0),
    "mev": ("energy", 1.602176634e-22, 0),
    "megaev": ("energy", 1.602176634e-13, 0),
    "j/mol": ("molar_energy", 1.0, 0),
    "kj/mol": ("molar_energy", 1e3, 0),
    "mol/l": ("concentration", 1.0, 0),
    "mmol/l": ("concentration", 1e-3, 0),
    "umol/l": ("concentration", 1e-6, 0),
    "a": ("current", 1.0, 0),
    "ma": ("current", 1e-3, 0),
    "ua": ("current", 1e-6, 0),
    "a/cm2": ("current_density", 1e4, 0),
    "ma/cm2": ("current_density", 10.0, 0),
    "w": ("power", 1.0, 0),
    "mw": ("power", 1e-3, 0),
    "kw": ("power", 1e3, 0),
    "megaw": ("power", 1e6, 0),
    "kg": ("mass", 1.0, 0),
    "g": ("mass", 1e-3, 0),
    "mg": ("mass", 1e-6, 0),
    "ug": ("mass", 1e-9, 0),
}


def _unit_info(unit):
    # The canonicalizer removes math-format carets; only an explicit
    # power of ten followed by a physical unit is a scale.
    factor = 1.0
    power = re.fullmatch(r"10([+-]?\d+)([a-z°%].*)", unit)
    if power and abs(int(power[1])) <= 25:
        factor = 10.0 ** int(power[1])
        unit = _unit(power[2])
    dimension, scale, offset = UNITS.get(unit, (unit, 1.0, 0.0))
    return dimension, factor * scale, offset, factor


def _axis_transform(prop, unit, calibration):
    axis = calibration.get("raw", {})
    if not _quantity(prop, axis.get("title")):
        return None
    expected = _unit(unit)
    observed = _unit(axis.get("unit_raw"))
    if not observed:
        suffix = re.search(r"[\[(]([^()\[\]]+)[\])]\s*$", axis.get("title") or "")
        observed = _unit(suffix.group(1)) if suffix else ""
    if not observed:
        if prop not in DIMENSIONLESS or expected not in ("cycle", "1"):
            return None
        observed = expected
    actual, scale, offset, factor = _unit_info(observed)
    wanted, ref_scale, ref_offset, _ = _unit_info(expected)
    if actual != wanted:
        return None
    multiplier = calibration.get("multiplier", 1.0)
    if factor != 1 and multiplier != 1:
        if not math.isclose(factor, multiplier):
            return None
        scale /= factor
    if prop == "temperature difference":
        offset = ref_offset = 0.0
    return dict(
        scale=scale / ref_scale,
        offset=(offset - ref_offset) / ref_scale,
        observed_unit=axis.get("unit_raw"),
        reference_unit=unit,
    )


def _label(value):
    # Keep case and polarity: Co != CO, +1 != -1. Canonicalize equivalent
    # decimal spellings in variable assignments and typography in formulae.
    text = (
        _unicode(value).replace(" ", "").replace("{", "").replace("}", "").replace("_", "").replace("$", "")
    )
    text = re.sub(r"(?<=[=+-])\.(?=\d)", "0.", text)
    return re.sub(r"(?<=\d)\.0+(?!\d)", "", text)


def _properties(target, raw):
    props = {dim: raw["prop_" + dim].casefold() for dim in ("x", "y")}
    changes = target.get("derived_label_corrections", [])
    for item in changes if isinstance(changes, list) else []:
        if item.get("series_id", raw["series_id"]) != raw["series_id"]:
            continue
        for dim in ("x", "y"):
            if item.get("field") in ("prop_" + dim, "series[*].prop_" + dim):
                value = (item.get("verified_value") or item.get("derived_value") or "").casefold()
                if "temperature difference" in value:
                    value = "temperature difference"
                if "hall resistivity" in value:
                    value = "hall resistivity"
                if "resistivity change" in value:
                    value = "resistivity change"
                if value:
                    props[dim] = value
    return props


def _references(documents):
    references = []
    targets = []
    for target in documents["starry_targets"]:
        source = target["source"]
        tid = target["target_id"]
        targets.append(
            dict(
                target_id=tid,
                doi=source.get("doi"),
                title=source.get("title"),
                figure_name=source.get("figure_name"),
                panel_letter=source.get("panel_letter"),
                reference_scope=target["quality"].get("reference_scope"),
            )
        )
        display = {s["series_id"]: s for s in target["display_reference"]["series"]}
        reviews = {s["series_id"]: s for s in documents["starry_reviews"][tid]["series_checks"]}
        for raw in target["series"]:
            sid = raw["series_id"]
            ref = display[sid]
            notes = target["display_conversion_notes"]
            props = _properties(target, raw)
            reviewed = target["quality"].get("pair_status") == "paired_visual_review" and all(
                reviews[sid].get(k) == "confirmed" for k in ("identity", "unit", "quantity")
            )
            out = dict(
                target_id=tid,
                series_id=sid,
                label=ref["matched_label"],
                source_sample_name=raw.get("source_sample_name"),
                prop_x=props["x"],
                prop_y=props["y"],
                reference_points=len(raw["x"]),
                reviewed=reviewed,
                point_matches=[],
                identity_evidence=None,
                view_id=None,
                parent_id=None,
                reason=None,
                assessed_rows=0,
                axis_eligible_series=0,
                identity_paired_series=0,
                scorable_series=0,
                axis_evidence=[],
                quantity_identified_series=0,
                unit_identified_series=0,
            )
            for dim in ("x", "y"):
                original = np.asarray(raw[dim], dtype=float)
                screen = np.asarray(ref[dim], dtype=float)
                scale = notes[dim]["scale"]
                offset = notes[dim]["offset"]
                if not (
                    len(original) == out["reference_points"] == len(screen)
                    and scale
                    and np.all(np.isfinite(original))
                    and np.all(np.isfinite(screen))
                    and np.allclose(original * scale + offset, screen, rtol=1e-9, atol=1e-12)
                ):
                    raise ValueError("invalid_reviewed_display_transform:" + sid)
                out.update(
                    {
                        f"reference_{dim}": screen.tolist(),
                        f"source_{dim}": original.tolist(),
                        f"unit_{dim}": ref["unit_" + dim],
                        f"source_unit_{dim}": raw["unit_" + dim],
                        f"conversion_{dim}": dict(scale=scale, offset=offset),
                    }
                )
            for n in LEVELS:
                for prefix in ("covered", "supported_rows", "envelope_covered"):
                    out[f"{prefix}_at_{n}"] = 0
            references.append(out)
    return targets, references


def _parents(prediction):
    parents = {}
    systems = {}
    for view in prediction.get("views", []):
        vid = view["view_id"]
        for branch in view.get("branches", []):
            measurement = branch.get("measurement") or {}
            semantic = branch.get("semantic") or view.get("semantic", {})
            cal = measurement.get("calibrations", {})
            for coord in semantic.get("coordinate", {}).get("systems", []):
                key = (vid, coord["coordinate_id"])
                systems[key] = {dim: cal.get(coord.get(dim + "_axis_id"), {}) for dim in ("x", "y")}
            legends = {e["entry_id"]: e.get("text") for e in semantic.get("legend", {}).get("entries", [])}
            for native in measurement.get("parents", []):
                key = (vid, native["parent_id"])
                if key in parents:
                    continue
                entry = native.get("entry_id")
                parents[key] = dict(
                    view_id=vid,
                    parent_id=native["parent_id"],
                    entry_id=entry,
                    kind=native["kind"],
                    legend_text=legends.get(entry),
                    children=list(native.get("input_child_ids", [])),
                    numeric_rows=0,
                    coordinate_ids=set(),
                    rows=[],
                    reason="no_verified_reference_identity",
                )
            for comp in measurement.get("components", []):
                if not comp.get("group_id"):
                    continue
                key = (vid, comp["group_id"])
                entry = comp.get("geometry", {}).get("entry_id") or next(
                    iter(comp.get("entry_ids", [])), None
                )
                if key not in parents:
                    parents[key] = dict(
                        view_id=vid,
                        parent_id=key[1],
                        entry_id=entry,
                        kind=comp["kind"],
                        legend_text=legends.get(entry),
                        children=[],
                        numeric_rows=0,
                        coordinate_ids=set(),
                        rows=[],
                        reason="no_verified_reference_identity",
                    )
                parent = parents[key]
                parent["children"].extend(c for c in comp.get("child_ids", []) if c not in parent["children"])
                parent["coordinate_ids"].add(comp.get("coordinate_id"))
                # Ordinal positions on a categorical axis also look numeric.
                # Only two independently calibrated physical axes can support
                # a comparison against Starrydata x/y values.
                local_calibrations = comp.get("calibrations", {})
                calibrated_xy = len(local_calibrations) == 2 and all(
                    axis.get("status") == "valid" and axis.get("kind") in ("linear", "log")
                    for axis in local_calibrations.values()
                )
                for i, r in enumerate(comp.get("rows", [])):
                    if comp["kind"] == "bar":
                        if _finite(r.get("start")) and _finite(r.get("end")):
                            parent["numeric_rows"] += 1
                        continue
                    if not (_finite(r.get("x")) and _finite(r.get("y"))):
                        continue
                    parent["numeric_rows"] += 1
                    if (
                        not calibrated_xy
                        or r.get("group_id") != key[1]
                        or r.get("child_id") not in comp.get("child_ids", [])
                    ):
                        continue
                    parent["rows"].append(
                        dict(
                            x=r["x"],
                            y=r["y"],
                            row_index=i,
                            component_id=comp["component_id"],
                            child_id=r["child_id"],
                            parent_id=key[1],
                            view_id=vid,
                            entry_id=entry,
                        )
                    )
    return parents, systems


def _label_evidence(ref_label, pred_label, source_sample):
    # A reviewed string may join the sample, orientation, subplot number
    # and descriptive colour/marker with semicolons. Only complete identifiers
    # count; a bare number, unit or drawing instruction cannot establish identity.
    label = _label(pred_label)
    if not label:
        return None
    words = _unicode(pred_label).casefold().strip()
    if re.fullmatch(
        r"(?:fig(?:ure)?|panel)\s*[.()a-z0-9-]+|(?:main|inset)(?:\s+panel)?|\(?[a-h]\)?|[0-9+.−-]+", words
    ):
        return None
    if re.fullmatch(
        r"(?:(?:open|solid|filled|hollow|dashed|dotted|line|curves?|symbol|white|black|red|blue|green|brown|orange|pink|purple|grey|gray|cyan|magenta|yellow|down|up|triangles?|squares?|diamonds?|circles?|stars?)\s*)+",
        words,
    ):
        return None
    if _unit(words) in UNITS or _unit(words) in {"t", "k", "cycle", "°c"}:
        return None
    if label == _label(ref_label):
        return "exact_reviewed_label"
    clauses = ref_label.split(";")
    if label == _label(clauses[0]):
        return "exact_reviewed_label_head"
    # Only explicit material/orientation descriptors are admitted as secondary
    # clauses; e.g. "1 MHz" may be a common acquisition setting for every trace.
    if words in {
        "in-plane",
        "out-of-plane",
        "parallel",
        "perpendicular",
        "as-grown",
        "annealed",
        "untreated",
    }:
        if any(label == _label(part) for part in clauses[1:]):
            return "unique_reviewed_condition_label"
    if source_sample and len(label) > 2 and _label(source_sample) == label:
        sample = _unicode(source_sample).strip()
        if re.search(r"(?<!\w)" + re.escape(sample) + r"(?!\w)", _unicode(ref_label)):
            return "source_name_confirmed_in_reviewed_label"
    return None


def _errors(ref, rows):
    points = np.column_stack([ref["reference_x"], ref["reference_y"]])
    spans = np.ptp(points, axis=0)
    if not rows or np.any(spans <= 0):
        return None
    raw = np.asarray([[r["x"], r["y"]] for r in rows])
    conversion = ref["axis_unit_transforms"]
    predicted = raw * [conversion[d]["scale"] for d in ("x", "y")] + [
        conversion[d]["offset"] for d in ("x", "y")
    ]
    return cdist(predicted / spans, points / spans, metric="chebyshev")


def _score(ref, parent):
    rows = parent["rows"]
    errors = _errors(ref, rows)
    if errors is None:
        ref["reason"] = "no_numeric_rows" if not rows else "zero_reference_span"
        return
    ref.update(scorable_series=1, assessed_rows=len(rows), reason="assessed")
    for n in LEVELS:
        pi, ri = _match(errors, n / 100)
        ref[f"covered_at_{n}"] = len(ri)
        ref[f"supported_rows_at_{n}"] = int(np.sum(errors.min(axis=1) <= n / 100))
        if n != 5:
            continue
        for i, j in zip(pi, ri):
            row = rows[i]
            match = dict(row, reference_index=int(j), error=float(errors[i, j]))
            for dim in ("x", "y"):
                conv = ref["conversion_" + dim]
                axis = ref["axis_unit_transforms"][dim]
                val = row[dim] * axis["scale"] + axis["offset"]
                match["pred_" + dim] = val
                match["ref_" + dim] = ref["reference_" + dim][j]
                match["raw_" + dim] = (val - conv["offset"]) / conv["scale"]
            ref["point_matches"].append(match)


def _series_counts(rows):
    fields = [
        "reference_points",
        "quantity_identified_series",
        "unit_identified_series",
        "axis_eligible_series",
        "identity_paired_series",
        "scorable_series",
        "assessed_rows",
    ]
    for n in LEVELS:
        fields.extend(f"{p}_at_{n}" for p in ("covered", "supported_rows", "envelope_covered"))
    return dict(reference_series=len(rows), **{k: sum(r[k] for r in rows) for k in fields})


def evaluate_starry(prediction, documents):
    targets, series = _references(documents)
    parents, systems = _parents(prediction)
    eligible = defaultdict(dict)
    axis_targets = defaultdict(set)
    for s in series:
        if not s["reviewed"]:
            s["reason"] = "reference_identity_or_units_not_reviewed"
            continue
        for key, axes in systems.items():
            transforms = {
                dim: _axis_transform(s["prop_" + dim], s["unit_" + dim], axes[dim]) for dim in ("x", "y")
            }
            observed = {dim: axes[dim].get("raw", {}) for dim in ("x", "y")}
            quantities = {dim: _quantity(s["prop_" + dim], obs.get("title")) for dim, obs in observed.items()}
            s["axis_evidence"].append(
                dict(
                    view_id=key[0],
                    coordinate_id=key[1],
                    observed_titles={d: obs.get("title") for d, obs in observed.items()},
                    observed_units={d: obs.get("unit_raw") for d, obs in observed.items()},
                    quantity_match=quantities,
                    quantity_and_unit_match={d: transforms[d] is not None for d in transforms},
                )
            )
            if all(quantities.values()):
                s["quantity_identified_series"] = 1
            if all(transforms.values()):
                s["unit_identified_series"] = 1
                eligible[s["series_id"]][key] = transforms
                axis_targets[key].add(s["target_id"])
    edges = defaultdict(list)
    degrees = Counter()
    for s in series:
        if s["reason"]:
            continue
        keys = list(eligible[s["series_id"]])
        if len(keys) != 1 or len(axis_targets[keys[0]]) != 1:
            s["reason"] = (
                "indistinguishable_panel_or_axes" if keys else "axis_quantity_or_display_unit_not_identified"
            )
            continue
        key = keys[0]
        s.update(
            axis_eligible_series=1,
            view_id=key[0],
            coordinate_id=key[1],
            axis_unit_transforms=eligible[s["series_id"]][key],
        )
        pool = []
        compatible = 0
        for pid, p in parents.items():
            if pid[0] != key[0] or p["coordinate_ids"] != {key[1]} or p["kind"] not in ("curve", "scatter"):
                continue
            compatible += 1
            pool.extend(p["rows"])
            proof = _label_evidence(s["label"], p["legend_text"], s["source_sample_name"])
            if proof:
                edges[s["series_id"]].append((pid, proof))
                degrees[pid] += 1
        errors = _errors(s, pool)
        if errors is not None:
            nearest = errors.min(axis=0)
            for n in LEVELS:
                s[f"envelope_covered_at_{n}"] = int(np.sum(nearest <= n / 100))
        s["reason"] = "no_predicted_xy_parent" if compatible == 0 else "no_unique_reviewed_legend_match"
    for s in series:
        choices = edges[s["series_id"]]
        if len(choices) != 1 or degrees[choices[0][0]] != 1:
            continue
        pid, proof = choices[0]
        p = parents[pid]
        s.update(parent_id=pid[1], identity_evidence=proof, identity_paired_series=1)
        p.update(reason="paired", reference_series_id=s["series_id"])
        _score(s, p)
    for p in parents.values():
        p.pop("rows")
        p["coordinate_ids"] = sorted(c for c in p["coordinate_ids"] if c is not None)
    counts = _series_counts(series)
    counts.update(
        images=1,
        targets=len(targets),
        parents=len(parents),
        numeric_parents=sum(p["numeric_rows"] > 0 for p in parents.values()),
        numeric_rows=sum(p["numeric_rows"] for p in parents.values()),
        images_with_numeric_rows=int(any(p["numeric_rows"] for p in parents.values())),
        images_with_covered_points=int(counts["covered_at_5"] > 0),
    )
    return dict(
        status="partial_reference_evaluated",
        counts=counts,
        targets=targets,
        series=series,
        parents=list(parents.values()),
    )


def starry_summary(samples):
    evaluated = [
        s["evaluation"] for s in samples if s["evaluation"].get("status") == "partial_reference_evaluated"
    ]
    counts = Counter()
    props = defaultdict(list)
    for item in evaluated:
        counts.update(item["counts"])
        for s in item["series"]:
            props[s["prop_y"]].append(s)
    return dict(
        summary=dict(
            counts,
            selected_images=len(samples),
            evaluated_images=len(evaluated),
            evaluation_errors=len(samples) - len(evaluated),
            reference_denominator_complete=len(samples) == len(evaluated),
        ),
        by_property_y={p: _series_counts(rs) for p, rs in sorted(props.items())},
        method="Only supplied reviewed digitized series. Match a unique observed coordinate system by quantity and displayed units, then a unique reviewed legend name. No curve-shape identity matching. Thresholds are fractions of the observed reference series x and y spans in linear display units. Covered points use one-to-one row assignment within both tolerances. Envelope proximity may reuse points from different parents and cannot establish identity. Missing points and unverifiable identities remain in the overall reference denominator.",
    )
