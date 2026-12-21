"""Convert Nikon Picture Control files (.NP3 / .NCP) into Lightroom / Camera Raw XMP presets.

Usage:
    python np3_to_xmp.py <input dir or file> <output dir> [--profile "Camera Neutral"]

The NP3 layout was reverse-engineered from Nikon Picture Control files:

    "NCP\\0" header, then records:  00 00 <id> 00 | u32 length (BE) | data
    Two-byte slider values are <raw> <type>; raw 0x80 = 0, 0xff = not used,
    0x01 = disabled (sliders are switched off when a custom tone curve is in use).

    id   meaning (Flexible Color)        units
    0x02 name (20 bytes, NUL padded)
    0x03 base Picture Control             00 20 = Flexible Color, 06 xx = mono, 08 xx = colour creative
    0x06 Sharpening                       raw-128 / 4   (-3 .. 9; not converted, see build_settings)
    0x07 Clarity                          raw-128 / 4   (-5 .. 5)
    0x08 Contrast (legacy)                raw-128 / 4
    0x0a Saturation (legacy)              raw-128 / 4
    0x0b Hue (legacy)                     raw-128 / 4
    0x14 Brightness                       raw-128 (not converted; not shown in NX Studio for Flexible Color)
    0x16 Mid-range sharpening             raw-128 / 4   (-5 .. 5)
    0x19 Contrast                         raw-128       (-100 .. 100)
    0x1a Highlights                       raw-128
    0x1b Shadows                          raw-128
    0x1c White level                      raw-128
    0x1d Black level                      raw-128
    0x1e Saturation                       raw-128       (-100 = monochrome)
    0x1f Colour blender: 8 colours x (hue, chroma, brightness), Red..Magenta, raw-128
    0x20 Colour grading: Shadows, Mid-tones, Highlights, each
         (hue u16 BE - 0x8000, chroma raw-128, brightness raw-128), 4 flag bytes,
         blending raw-128, flag, balance raw-128, flag
    After the records: optional comment (00 01 01 00 | u32 len | UTF-8 text) and an
    optional tone curve block starting with "BI0" whose last 257 big-endian u16 values
    (0..32767), immediately before the 4 trailing zero bytes, are the final curve LUT.

Field offsets agree with ssssota/nikon-flexible-color-picture-control and
github.com/justinthevoid/recipe. The two disagree on the colour grading zone order;
NX Studio settles it: "KOLORA PUSHED" shows Highlights hue 235 / brightness -50, the
values stored in the third zone, so the zones are stored Shadows, Mid-tone, Highlights
(as justinthevoid/recipe has it; ssssota has them reversed). The same file shows
Clarity -1.50 (0x07) and Mid-range sharpening +0.75 (0x16), confirming those two fields.
"""
import argparse
import os
import sys
import uuid
from xml.sax.saxutils import escape

HSL_COLOURS = ["Red", "Orange", "Yellow", "Green", "Aqua", "Blue", "Purple", "Magenta"]
# Byte offsets of the three colour grading zones inside record 0x20 (confirmed in NX Studio).
GRADING_ZONES = {"shadows": 0, "midtones": 4, "highlights": 8}
CURVE_MAX_POINTS = 16  # Lightroom's editable point curve limit


def clamp(v, lo, hi):
    return max(lo, min(hi, v))


def rnd(v):
    """Round half away from zero (Python's round() sends 2.5 to 2 but 7.5 to 8)."""
    return int(v + 0.5) if v >= 0 else -int(-v + 0.5)


def parse(path):
    d = open(path, "rb").read()
    if not d.startswith(b"NCP\0"):
        raise ValueError("not a Nikon Picture Control file")
    info = {"records": {}, "comment": "", "lut": None, "name": None}
    rec = info["records"]
    i = 4
    end_of_records = None
    # Modern (0310) layout: TLV records.
    if d[4:8] == b"\0\0\1\0":
        while i + 8 <= len(d) and d[i] == 0 and d[i + 1] == 0 and d[i + 3] == 0:
            tid = d[i + 2]
            ln = int.from_bytes(d[i + 4:i + 8], "big")
            rec[tid] = d[i + 8:i + 8 + ln]
            i += 8 + ln
            if tid == 0x20:
                break
        end_of_records = i
        if 2 in rec:
            info["name"] = rec[2].split(b"\0")[0].decode("utf-8", "replace")
        tail = d[end_of_records:]
        if tail[:4] == b"\0\1\1\0":
            cl = int.from_bytes(tail[4:8], "big")
            text = tail[8:8 + cl].decode("utf-8", "replace")
            info["comment"] = "".join(ch for ch in text if ch in "\n\t" or ord(ch) >= 32).strip()
            end_of_records += 8 + cl  # so a comment containing "BI0" is never taken for the curve
    else:
        # Legacy (0100) .NCP layout: name at 0x10, base at 0x24.
        info["name"] = d[0x10:0x24].split(b"\0")[0].decode("utf-8", "replace")
        info["legacy_base"] = d[0x24:0x26]
    b = d.find(b"BI0", end_of_records or 4)
    if b >= 0:
        end = len(d) - 4
        info["lut"] = [int.from_bytes(d[end - 514 + 2 * k:end - 512 + 2 * k], "big") for k in range(257)]
    return info


def slider(rec, tid, scale=1.0):
    """Return the signed value of a two-byte slider, or None if unused/disabled."""
    v = rec.get(tid)
    if not v or len(v) != 2 or v[0] in (0xFF, 0x01):
        return None
    return (v[0] - 128) * scale


def spline_slopes(X, Y):
    """Slopes of the cubic spline Adobe draws through point-curve points (DNG SDK dng_spline_solver)."""
    n = len(X)
    S = [0.0] * n
    A = X[1] - X[0]
    B = (Y[1] - Y[0]) / A
    S[0] = B
    for j in range(2, n):
        C = X[j] - X[j - 1]
        D = (Y[j] - Y[j - 1]) / C
        S[j - 1] = (B * C + D * A) / (A + C)
        A, B = C, D
    S[n - 1] = 2 * B - S[n - 2]
    S[0] = 2 * S[0] - S[1]
    if n > 2:
        E, F, G = [0.0] * n, [0.0] * n, [0.0] * n
        F[0], E[n - 1] = 0.5, 0.5
        G[0] = 0.75 * (S[0] + S[1])
        G[n - 1] = 0.75 * (S[n - 2] + S[n - 1])
        for j in range(1, n - 1):
            A = (X[j + 1] - X[j - 1]) * 2
            E[j] = (X[j + 1] - X[j]) / A
            F[j] = (X[j] - X[j - 1]) / A
            G[j] = 1.5 * S[j]
        for j in range(1, n):
            A = 1 - F[j - 1] * E[j]
            if j != n - 1:
                F[j] /= A
            G[j] = (G[j] - G[j - 1] * E[j]) / A
        for j in range(n - 2, -1, -1):
            G[j] -= F[j] * G[j + 1]
        S = G
    return S


def spline_eval(X, Y, S, x):
    if x <= X[0]:
        return Y[0]
    if x >= X[-1]:
        return Y[-1]
    j = 1
    while X[j] < x:
        j += 1
    if x == X[j]:
        return Y[j]
    A = X[j] - X[j - 1]
    B = (x - X[j - 1]) / A
    C = (X[j] - x) / A
    return ((Y[j - 1] * (2 - C + B) + S[j - 1] * A * B) * C * C) + ((Y[j] * (2 - B + C) - S[j] * A * C) * B * B)


def lut_to_points(lut, max_points=CURVE_MAX_POINTS, tol=0.5):
    """Fit at most max_points integer points whose Lightroom spline follows the 257-entry LUT.

    Returns the points plus the largest deviation from Nikon's curve, in 8-bit levels.
    """
    def target(x):  # x on 0..255 -> Nikon output on 0..255
        f = x * 256 / 255
        k = int(f)
        a, b = lut[k], lut[min(256, k + 1)]
        return (a + (b - a) * (f - k)) * 255 / 32767

    tgt = [target(x) for x in range(256)]

    def error(pts):
        X = [p[0] for p in pts]
        Y = [p[1] for p in pts]
        S = spline_slopes(X, Y)
        worst, at, total = 0.0, None, 0.0
        for x in range(256):
            e = abs(clamp(spline_eval(X, Y, S, x), 0, 255) - tgt[x])
            total += e
            if e > worst:
                worst, at = e, x
        return worst, total, at

    pts = {0: round(tgt[0]), 255: round(tgt[255])}
    while len(pts) < max_points:  # greedy: add a point where the spline is furthest off
        worst, _, at = error(sorted(pts.items()))
        if worst < tol or at in pts:
            break
        pts[at] = round(tgt[at])
    P = sorted(pts.items())
    best = error(P)
    for _ in range(30):  # nudge interior points to cut the worst-case error
        improved = False
        for i in range(1, len(P) - 1):
            for dx in (-3, -2, -1, 1, 2, 3):
                x = P[i][0] + dx
                if not P[i - 1][0] < x < P[i + 1][0]:
                    continue
                for dy in (-2, -1, 0, 1, 2):
                    cand = P[:i] + [(x, clamp(round(tgt[x]) + dy, 0, 255))] + P[i + 1:]
                    e = error(cand)
                    if e[0] < best[0] - 1e-9:
                        P, best, improved = cand, e, True
        if not improved:
            break
    return P, best[0]


def build_settings(info):
    rec = info["records"]
    s = {}
    notes = []
    base = rec.get(3, info.get("legacy_base", b""))
    mono = len(base) == 2 and base[0] == 0x06

    # 0x06 Sharpening is deliberately not converted: Nikon's is output sharpening for the
    # camera's JPEG, not Lightroom's raw capture sharpening, and many recipes set it to 0 or
    # below, which would switch Lightroom's sharpening off. Presets leave Detail untouched.
    clar = slider(rec, 0x07, 0.25)
    if clar is not None:
        s["Clarity2012"] = clamp(rnd(clar * 10), -100, 100)
    mid = slider(rec, 0x16, 0.25)
    if mid is not None:
        s["Texture"] = clamp(rnd(mid * 10), -100, 100)
    # 0x14 (overall Brightness, only +-1 in 8 recipes) is deliberately not converted: NX Studio
    # shows no such control for Flexible Color recipes, so its effect and units are unconfirmed.

    for tid, key in [(0x19, "Contrast2012"), (0x1A, "Highlights2012"), (0x1B, "Shadows2012"),
                     (0x1C, "Whites2012"), (0x1D, "Blacks2012"), (0x1E, "Saturation")]:
        raw = rec.get(tid)
        v = slider(rec, tid)
        if v is not None:
            s[key] = clamp(rnd(v), -100, 100)
        elif raw and raw[0] == 0x01:  # switched off by a custom tone curve
            s[key] = 0

    # Legacy (non Flexible Color) sliders, in Nikon's +-3 style units.
    lc = slider(rec, 0x08, 0.25)
    if lc and not s.get("Contrast2012"):
        s["Contrast2012"] = clamp(rnd(lc * 15), -100, 100)
    ls = slider(rec, 0x0A, 0.25)
    if ls is not None:
        s["Saturation"] = clamp(rnd(ls * 15), -100, 100)
    lh = slider(rec, 0x0B, 0.25)
    if lh is not None and lh:
        notes.append("legacy hue shift %+g not converted" % lh)
    if len(base) == 2 and base != b"\x00\x20" and not mono:
        notes.append("based on a built-in Nikon creative Picture Control (%s); "
                     "its proprietary look cannot be reproduced, only the adjustments on top" % base.hex())

    if s.get("Saturation") == -100 or mono:
        mono = True
        s.pop("Saturation", None)

    blender = rec.get(0x1F)
    if blender and len(blender) >= 24 and mono:
        for n, colour in enumerate(HSL_COLOURS):
            s["GrayMixer" + colour] = clamp(blender[3 * n + 2] - 128, -100, 100)
    elif mono:  # no blender stored (old .NCP): neutral B&W mix rather than whatever the photo had
        for colour in HSL_COLOURS:
            s["GrayMixer" + colour] = 0
    elif blender and len(blender) >= 24:
        for n, colour in enumerate(HSL_COLOURS):
            h, c, l = (blender[3 * n + j] - 128 for j in range(3))
            s["HueAdjustment" + colour] = clamp(h, -100, 100)
            s["SaturationAdjustment" + colour] = clamp(c, -100, 100)
            s["LuminanceAdjustment" + colour] = clamp(l, -100, 100)

    grade = rec.get(0x20)
    if grade and len(grade) >= 20:
        def zone(name):
            o = GRADING_ZONES[name]
            hue = (int.from_bytes(grade[o:o + 2], "big") & 0x0FFF) % 360
            # Nikon desaturates monochrome recipes after grading, so only zone brightness survives;
            # Lightroom grades after its B&W conversion and would tint the picture instead.
            chroma = 0 if mono else clamp(grade[o + 2] - 128, 0, 100)
            return hue, chroma, clamp(grade[o + 3] - 128, -100, 100)
        (hh, hs, hl), (mh, ms, ml), (sh, ss, sl) = zone("highlights"), zone("midtones"), zone("shadows")
        s.update({
            "ColorGradeGlobalHue": 0, "ColorGradeGlobalSat": 0, "ColorGradeGlobalLum": 0,
            "SplitToningHighlightHue": hh, "SplitToningHighlightSaturation": hs, "ColorGradeHighlightLum": hl,
            "ColorGradeMidtoneHue": mh, "ColorGradeMidtoneSat": ms, "ColorGradeMidtoneLum": ml,
            "SplitToningShadowHue": sh, "SplitToningShadowSaturation": ss, "ColorGradeShadowLum": sl,
            "ColorGradeBlending": clamp(grade[16] - 128, 0, 100),
            "SplitToningBalance": clamp(grade[18] - 128, -100, 100),
        })

    s["ConvertToGrayscale"] = "True" if mono else "False"
    return s, mono, notes


UNSIGNED = ("Hue", "Sat", "Saturation", "Blending", "Sharpness")


def fmt(k, v):
    if isinstance(v, str):
        return v
    if k.endswith(UNSIGNED) and not k.startswith(("SaturationAdjustment", "HueAdjustment")) and k != "Saturation":
        return str(int(v))
    if isinstance(v, float):
        return "%+.2f" % v
    return "%+d" % v if v else "0"


def to_xmp(info, group, profile=None):
    s, mono, notes = build_settings(info)
    name = info["name"]
    curve = lut_to_points(info["lut"])[0] if info["lut"] else [(0, 0), (255, 255)]
    attrs = {
        "PresetType": "Normal",
        "Cluster": "",
        "UUID": uuid.uuid5(uuid.NAMESPACE_URL, "np3:" + group + "/" + name).hex.upper(),
        "SupportsAmount2": "True",
        "SupportsAmount": "True",
        "SupportsColor": "True",
        "SupportsMonochrome": "True",
        "SupportsHighDynamicRange": "True",
        "SupportsNormalDynamicRange": "True",
        "SupportsSceneReferred": "True",
        "SupportsOutputReferred": "True",
        "RequiresRGBTables": "False",
        "CameraModelRestriction": "",
        "Copyright": "",
        "ContactInfo": "",
        "Version": "16.0",
        "ProcessVersion": "15.4",
        "ToneCurveName2012": "Linear" if curve == [(0, 0), (255, 255)] else "Custom",
        # Nikon has no parametric curve: keep Lightroom's neutral so earlier edits can't stack on the look.
        "ParametricShadows": "0",
        "ParametricDarks": "0",
        "ParametricLights": "0",
        "ParametricHighlights": "0",
        "ParametricShadowSplit": "25",
        "ParametricMidtoneSplit": "50",
        "ParametricHighlightSplit": "75",
        "HasSettings": "True",
    }
    if profile and not mono:
        attrs["CameraProfile"] = profile
    for k, v in s.items():
        attrs[k] = fmt(k, v)
    desc = info["comment"]
    if notes:
        desc = (desc + "\n\n" if desc else "") + "Converter notes: " + "; ".join(notes)

    def alt(tag, text):
        return ("   <crs:%s>\n    <rdf:Alt>\n     <rdf:li xml:lang=\"x-default\">%s</rdf:li>\n"
                "    </rdf:Alt>\n   </crs:%s>\n" % (tag, escape(text), tag))

    def seq(tag, pts):
        items = "".join("     <rdf:li>%d, %d</rdf:li>\n" % p for p in pts)
        return "   <crs:%s>\n    <rdf:Seq>\n%s    </rdf:Seq>\n   </crs:%s>\n" % (tag, items, tag)

    attr_text = "".join('   crs:%s="%s"\n' % (k, escape(str(v), {'"': "&quot;"})) for k, v in attrs.items())
    body = alt("Name", name) + alt("ShortName", "") + alt("SortName", "") + alt("Group", group)
    body += alt("Description", desc)
    body += seq("ToneCurvePV2012", curve)
    for ch in ("Red", "Green", "Blue"):
        body += seq("ToneCurvePV2012" + ch, [(0, 0), (255, 255)])
    return ('<x:xmpmeta xmlns:x="adobe:ns:meta/" x:xmptk="Adobe XMP Core 7.0-c000 1.000000, 0000/00/00-00:00:00">\n'
            ' <rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">\n'
            '  <rdf:Description rdf:about=""\n'
            '    xmlns:crs="http://ns.adobe.com/camera-raw-settings/1.0/"\n'
            + attr_text.rstrip("\n") + ">\n" + body +
            "  </rdf:Description>\n </rdf:RDF>\n</x:xmpmeta>\n"), notes


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--profile", help='camera profile to set on colour presets, e.g. "Camera Neutral"')
    ap.add_argument("--group-prefix", default="Nikon Recipes")
    ap.add_argument("--flat", action="store_true",
                    help="write every preset into one folder (easy to select all in Lightroom's import dialog)")
    a = ap.parse_args()

    files = []
    if os.path.isfile(a.src):
        files = [(os.path.dirname(a.src), a.src)]
    else:
        for root, _, names in os.walk(a.src):
            for n in names:
                if n.lower().endswith((".np3", ".ncp")):
                    files.append((root, os.path.join(root, n)))
    ok = fail = 0
    for root, path in sorted(files):
        rel_dir = os.path.relpath(os.path.dirname(path), a.src if os.path.isdir(a.src) else root)
        group = a.group_prefix if rel_dir == "." else a.group_prefix + " - " + rel_dir.replace(os.sep, " - ")
        try:
            info = parse(path)
            if not info["name"]:
                info["name"] = os.path.splitext(os.path.basename(path))[0]
            xmp, notes = to_xmp(info, group, a.profile)
        except Exception as e:  # keep going, report at the end
            print("FAILED %s: %s" % (path, e), file=sys.stderr)
            fail += 1
            continue
        stem = os.path.splitext(os.path.basename(path))[0]
        out_dir = a.dst if a.flat else os.path.join(a.dst, rel_dir)
        os.makedirs(out_dir, exist_ok=True)
        out = os.path.join(out_dir, stem + ".xmp")
        if a.flat and os.path.exists(out):  # same file name in two source folders
            out = os.path.join(out_dir, "%s - %s.xmp" % (os.path.basename(rel_dir), stem))
        with open(out, "w", encoding="utf-8", newline="\n") as f:
            f.write(xmp)
        for n in notes:
            print("note %s: %s" % (os.path.basename(path), n))
        ok += 1
    print("converted %d file(s), %d failed -> %s" % (ok, fail, a.dst))
    return 1 if fail else 0


if __name__ == "__main__":
    sys.exit(main())
