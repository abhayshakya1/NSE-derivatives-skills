"""Render the NSE Paper Desk page: web/desk_template.html + a dashboard.json (from dashboard.py) -> one HTML file,
which is published as a private web page and republished after each refresh.
  python3 render_desk.py dashboard.json out.html | python3 render_desk.py demo"""
import json, pathlib, re, sys

ROOT = pathlib.Path(__file__).resolve().parents[1]


def journal_panel(md):
    """Research panel fields from the journal text. dashboard.py calls this on the server; the render calls it again
    on the laptop's journal, because the server's copy of RESEARCH.md is not kept current (it stood at 14-Oct-2026,
    69 findings, until this was noticed on 15-Dec)."""
    L = md.splitlines()
    fl = [l[4:] for l in L if re.match(r"### F\d", l)]
    log = [l[2:] for l in L if l.startswith("- 2026")]
    last = log[-1] if log else ""
    return {"findings": max((int(re.match(r"F(\d+)", x).group(1)) for x in fl), default=0),  # the highest number: F73-F80 are log lines, not headings
            "latest": fl[-6:][::-1],
            "open_items": [l.strip()[6:].replace("**", "") for l in L if l.strip().startswith("- [ ]")][:8],
            "last_log": last if len(last) <= 120 else last[:119] + "…"}


def demo():
    p = journal_panel("### F1 (a) — x\n### Forward notes\n### F2 (b) — y\n- [ ] **open** one\n- [x] done\n  - [ ] nested open\n"
                      "- 2026-10-01 it1: first\n- 2026-10-02 " + "z" * 200 + "\n")
    assert p["findings"] == 2 and p["latest"] == ["F2 (b) — y", "F1 (a) — x"], p
    assert p["open_items"] == ["open one", "nested open"] and p["last_log"] == "2026-10-02 " + "z" * 108 + "…", p
    assert journal_panel("") == {"findings": 0, "latest": [], "open_items": [], "last_log": ""}
    print("demo ok")


if __name__ == "__main__":
    if sys.argv[1:] == ["demo"]:
        sys.exit(demo())
    data, out = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
    t = (ROOT / "web/desk_template.html").read_text()
    assert t.count("/*DATA*/null") == 1
    d = json.loads(data.read_text())
    if (ROOT / "RESEARCH.md").exists():  # the journal next to this checkout is the current one
        d["research"] = {**d.get("research", {}), **journal_panel((ROOT / "RESEARCH.md").read_text())}
    payload = json.dumps(d, separators=(",", ":")).replace("</", "<\\/")  # keep </script> inert
    out.write_text(t.replace("/*DATA*/null", payload))
    print(out, out.stat().st_size, "bytes")
