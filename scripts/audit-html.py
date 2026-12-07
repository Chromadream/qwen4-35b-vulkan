#!/usr/bin/env python3
"""Audit demos/tic-tac-toe.html in a real browser.

Two checks:
  1. Walk every element and its ::before/::after pseudo-elements, read the
     computed color, background, border and outline, and flag any colour that is
     white or near white.
  2. Play a full game by clicking cells, confirm a win is declared, and confirm
     that moves are refused after the game ends.

The page is copied with an audit script appended, then loaded in the cached
Chrome headless shell with --dump-dom. The result arrives as a JSON block in the
DOM, so this needs no extra packages.
"""

import html as html_module
import json
import pathlib
import re
import subprocess
import sys

PROJECT = pathlib.Path(__file__).resolve().parent.parent
PAGE = PROJECT / "demos" / "tic-tac-toe.html"
WORK = PROJECT / "logs" / "ttt-audit.html"
CHROME = (
    pathlib.Path.home()
    / ".cache/ms-playwright/chromium_headless_shell-1208"
    / "chrome-headless-shell-linux64/chrome-headless-shell"
)

AUDIT_SCRIPT = r"""
<script>
window.addEventListener('load', () => {
  const report = { colors: [], whiteHits: [], gameplay: [], errors: [] };

  window.addEventListener('error', e => report.errors.push(String(e.message)));

  function lin(c) {
    c /= 255;
    return c <= 0.03928 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4);
  }

  // A colour counts as white when it is bright and has almost no hue.
  function classify(css) {
    if (!css) return null;
    const m = css.match(/rgba?\(([^)]+)\)/);
    if (!m) return null;
    const p = m[1].split(',').map(Number);
    const [r, g, b] = p;
    const a = p.length > 3 ? p[3] : 1;
    if (a === 0) return null;
    const lum = 0.2126 * lin(r) + 0.7152 * lin(g) + 0.0722 * lin(b);
    const max = Math.max(r, g, b);
    const min = Math.min(r, g, b);
    const sat = max === 0 ? 0 : (max - min) / max;
    return { css: `rgb(${r},${g},${b})`, alpha: a, lum, sat };
  }

  const props = ['color', 'backgroundColor', 'borderTopColor', 'borderRightColor',
                 'borderBottomColor', 'borderLeftColor', 'outlineColor',
                 'caretColor', 'textDecorationColor', 'columnRuleColor'];

  function inspect(el, pseudo) {
    const cs = getComputedStyle(el, pseudo || null);
    const name = el.tagName.toLowerCase() +
      (el.className && typeof el.className === 'string' && el.className.trim()
        ? '.' + el.className.trim().split(/\s+/).join('.') : '') +
      (pseudo || '');
    for (const prop of props) {
      const c = classify(cs[prop]);
      if (!c) continue;
      report.colors.push({ el: name, prop, ...c });
      // White or near white: luminance above 0.85 and saturation below 12%.
      if (c.lum > 0.85 && c.sat < 0.12) {
        report.whiteHits.push({ el: name, prop, ...c });
      }
    }
  }

  const all = Array.from(document.querySelectorAll('*'));
  for (const el of all) {
    inspect(el, null);
    inspect(el, '::before');
    inspect(el, '::after');
  }

  // Find the board: the largest group of 9 siblings that share a tag and class.
  const groups = new Map();
  for (const el of all) {
    const key = el.tagName + '|' + (typeof el.className === 'string' ? el.className : '');
    if (!groups.has(key)) groups.set(key, []);
    groups.get(key).push(el);
  }
  let cells = null;
  for (const list of groups.values()) {
    if (list.length === 9) {
      const parents = new Set(list.map(e => e.parentNode));
      if (parents.size === 1) { cells = list; break; }
    }
  }

  if (!cells) {
    report.gameplay.push({ step: 'locate board', ok: false,
      detail: 'no group of 9 sibling elements found' });
  } else {
    const click = (i) => {
      cells[i].dispatchEvent(new MouseEvent('click', { bubbles: true }));
      cells[i].click();
    };
    const text = () => document.body.innerText.replace(/\s+/g, ' ').trim();

    report.gameplay.push({ step: 'board found', ok: true,
      detail: cells.map(c => c.textContent.trim() || '_').join('|') });

    // X wins the top row: X at 0, O at 3, X at 1, O at 4, X at 2.
    click(0); report.gameplay.push({ step: 'click 0', ok: cells[0].textContent.trim() !== '', after: text().slice(0, 160) });
    click(3); report.gameplay.push({ step: 'click 3', ok: cells[3].textContent.trim() !== '', after: text().slice(0, 160) });
    click(1); report.gameplay.push({ step: 'click 1', ok: cells[1].textContent.trim() !== '', after: text().slice(0, 160) });
    click(4); report.gameplay.push({ step: 'click 4', ok: cells[4].textContent.trim() !== '', after: text().slice(0, 160) });
    click(2); report.gameplay.push({ step: 'click 2', ok: cells[2].textContent.trim() !== '', after: text().slice(0, 160) });

    const afterWin = text();
    report.gameplay.push({
      step: 'win declared', ok: /win|won|winner|line/i.test(afterWin), after: afterWin.slice(0, 200),
    });

    // After the game ends, a click on an empty cell must not place a mark.
    const emptyIndex = cells.findIndex(c => c.textContent.trim() === '');
    if (emptyIndex >= 0) {
      const before = cells[emptyIndex].textContent.trim();
      click(emptyIndex);
      const after = cells[emptyIndex].textContent.trim();
      report.gameplay.push({
        step: 'locked after win', ok: before === '' && after === '',
        detail: `cell ${emptyIndex} "${before}" -> "${after}"`,
      });
    }

    // The reset control should clear the board.
    const buttons = Array.from(document.querySelectorAll('button,input[type=button],input[type=reset]'));
    const reset = buttons.find(b => /reset|restart|new|clear|again/i.test(b.textContent + ' ' + (b.value || '')));
    if (reset) {
      reset.click();
      const marks = cells.filter(c => c.textContent.trim() !== '').length;
      report.gameplay.push({ step: 'reset clears board', ok: marks === 0,
        detail: `${marks} cells still filled` });
    } else {
      report.gameplay.push({ step: 'reset control', ok: false,
        detail: 'no reset button found' });
    }
  }

  const out = document.createElement('pre');
  out.id = 'audit-result';
  out.textContent = 'AUDIT_JSON_START' + JSON.stringify(report) + 'AUDIT_JSON_END';
  document.body.appendChild(out);
});
</script>
"""


def main():
    if not PAGE.exists():
        sys.exit(f"error: {PAGE} does not exist")
    if not CHROME.exists():
        sys.exit(f"error: chrome headless shell not found at {CHROME}")

    html = PAGE.read_text()
    WORK.parent.mkdir(parents=True, exist_ok=True)
    WORK.write_text(html.replace("</body>", AUDIT_SCRIPT + "</body>"))

    proc = subprocess.run(
        [
            str(CHROME),
            "--headless",
            "--disable-gpu",
            "--no-sandbox",
            "--virtual-time-budget=5000",
            "--dump-dom",
            WORK.as_uri(),
        ],
        capture_output=True,
        text=True,
        timeout=180,
    )
    dom = proc.stdout
    # Match the rendered element, not the marker strings inside the script.
    match = re.search(r'<pre id="audit-result">(.*?)</pre>', dom, re.S)
    if not match:
        print(dom[:2000])
        sys.exit("error: audit script did not run")

    # --dump-dom serialises the page, so quotes inside the <pre> arrive escaped.
    payload = html_module.unescape(match.group(1))
    payload = payload.split("AUDIT_JSON_START", 1)[-1].replace("AUDIT_JSON_END", "")
    report = json.loads(payload)

    print("=== computed-style white audit ===")
    print(f"  elements inspected: {len(re.findall(r'<[a-zA-Z]', html))}"
          f"  colour values collected: {len(report['colors'])}")
    if report["whiteHits"]:
        print(f"  WHITE HITS: {len(report['whiteHits'])}")
        for hit in report["whiteHits"][:15]:
            print(f"    {hit['el']} {hit['prop']} = {hit['css']} "
                  f"(lum {hit['lum']:.3f}, sat {hit['sat']:.3f})")
    else:
        brightest = max(report["colors"], key=lambda c: c["lum"])
        print("  no white or near-white colour found")
        print(f"  brightest colour: {brightest['css']} on {brightest['el']} "
              f"(luminance {brightest['lum']:.3f}, saturation {brightest['sat']:.3f})")

    print("\n=== gameplay ===")
    failures = 0
    for step in report["gameplay"]:
        mark = "ok  " if step["ok"] else "FAIL"
        if not step["ok"]:
            failures += 1
        print(f"  [{mark}] {step['step']}: {step.get('detail') or step.get('after', '')[:120]}")

    if report["errors"]:
        print("\n=== javascript errors ===")
        for err in report["errors"]:
            print(f"  {err}")
            failures += 1

    print()
    if report["whiteHits"] or failures:
        sys.exit(f"FAILED: {len(report['whiteHits'])} white hits, {failures} gameplay failures")
    print("PASS")


if __name__ == "__main__":
    main()
