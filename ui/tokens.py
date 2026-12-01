# In plain words: this file holds small lookup tables that decide how each state looks on screen. A "state" is
# something like a risk level ("High Risk"), an identity-check result ("Verified") or a pipeline step ("running").
# Each state gets a tone, which is a colour used as the CSS class t-<tone> from assets/app.css (ok = green,
# warn = amber, accent = red, critical = dark red, info = blue, ink/ink2/ink3 = black and greys). Most also get a
# glyph, a small shape drawn in ui/components.py (dot, tri = triangle, dia = diamond, ring = empty circle,
# run = dashed ring). ui/components.py and app.py read these tables, and agents/pdf_report.py reuses some of them so
# the PDF matches the screen. These tables only change how things look; they never change a score or a verdict.

"""Design tokens mapped to product states.

Tones are CSS classes (`t-<tone>`) defined in assets/app.css; shapes are the SVG status glyphs in components.py.
Colour is never the only signal: every state pairs a glyph shape with a text label.
"""
from __future__ import annotations

# Risk level -> (tone, one-line meaning shown under the verdict)
RISK = {
    "Critical Risk": ("critical", "Strong warning signs, corroborated by sources outside the message."),
    "High Risk": ("accent", "Strong warning signs in the message and the checks."),
    "Moderate Risk": ("warn", "Some warning signs. Verify independently before you act."),
    "Low Risk": ("ok", "Few or no warning signs found. This is not a guarantee."),
    "Insufficient Evidence": ("info", "Not enough information to judge either way."),
}
# Most serious first. Used to list the five levels in "Recent cases" and in the History page's "Verdict" filter.
RISK_ORDER = ["Critical Risk", "High Risk", "Moderate Risk", "Low Risk", "Insufficient Evidence"]

# Verification / check status -> (tone, glyph)
# The pattern: green dot = good, red triangle = a problem, amber diamond = an open question, grey ring = nothing to
# check against.
CHECK_STATUS = {
    "Verified": ("ok", "dot"), "Consistent": ("ok", "dot"), "Not detected": ("ok", "dot"),
    "Inconsistent": ("accent", "tri"), "Detected": ("accent", "tri"), "Reports found": ("accent", "tri"),
    "Unverified": ("warn", "dia"), "Needs review": ("warn", "dia"),
    "Not enough information": ("ink2", "ring"), "None found": ("ink2", "ring"),
}

# Indicator severity -> (tone, glyph); positive signals use ("ok", "dot")
SEVERITY = {"Critical": ("critical", "tri"), "High": ("accent", "tri"), "Medium": ("warn", "dia"), "Low": ("ink2", "ring")}

# Risk level glyphs for compact lists (history, recent cases)
RISK_GLYPH = {"Critical Risk": "tri", "High Risk": "tri", "Moderate Risk": "dia", "Low Risk": "dot",
              "Insufficient Evidence": "ring"}

# Pipeline step state -> (tone, glyph)
# "running" uses the dashed ring, so a step in progress looks different from one that is still waiting.
STEP = {"waiting": ("ink3", "ring"), "running": ("ink", "run"), "completed": ("ok", "dot"),
        "degraded": ("warn", "dia"), "failed": ("accent", "tri")}

# Sidebar system rows -> (tone, glyph)
# "blocked" uses --critical: the sidebar sits on --well, where vermilion is only 4.25:1
# (4.25:1 is the colour contrast against that background; accessibility guidelines ask for at least 4.5:1.)
SYSTEM = {"on": ("ok", "dot"), "missing": ("warn", "dia"), "off": ("ink2", "ring"), "blocked": ("critical", "tri")}

# Short display labels for the stored input types (stored values stay unchanged)
INPUT_LABELS = {"Job Offer": "Job offer", "Suspicious Message": "Message", "Website URL": "Website",
                "Company Name": "Company", "Email Address": "Email"}

# How many of the three bars in the confidence meter (under the verdict) are filled in.
CONFIDENCE_BARS = {"Low": 1, "Medium": 2, "High": 3}
