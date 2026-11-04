# mfGARCH Python — Installation

## Requirements

- Python 3.8 or newer (tested on 3.11)
- numpy, scipy, pandas, matplotlib, statsmodels, seaborn
- No compiler, no optional accelerator, no network access

## Install

From the project root:

```bash
pip install -e .
```

That is all that is needed; `pip` resolves the six runtime dependencies from
`pyproject.toml`.  To install them manually first:

```bash
pip install -r requirements.txt
pip install -e .
```

Development extras (pytest, black, flake8) are declared separately:

```bash
pip install -e ".[dev]"
```

A virtual environment avoids permission problems:

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -e .
```

## Verify the installation

```bash
python quick_test.py
```

Expected output (plain ASCII, so it works in a Windows console with the
default code page):

```
mfGARCH - quick test
==================================================
[ OK ] imports
[ OK ] package structure
[ OK ] data creation
[ OK ] weighting functions
[ OK ] simulation
[ OK ] validation
[ OK ] estimation
==================================================
Result: 7/7 checks passed
```

Run the full suite (no pytest required):

```bash
python -m unittest discover -s tests -v
```

Expected: `Ran 51 tests` followed by `OK`.

A short interactive check:

```python
import mfgarch
from mfgarch import load_sample_data, calculate_phi

data = load_sample_data("financial")
print(data.shape)

weights = calculate_phi(1.0, 2.0, 12)
print(weights.sum())        # 1.0
```

## Troubleshooting

- **`ModuleNotFoundError: No module named 'mfgarch'`** — run the commands from
  the project root, or install with `pip install -e .`.
- **`UnicodeEncodeError: 'gbk' codec ...`** — the console code page cannot
  render non-ASCII output from your own script.  Set
  `set PYTHONIOENCODING=utf-8` (Windows) before running it.  The bundled
  scripts only print ASCII.
- **Plots do not appear on a headless machine** — set
  `MPLBACKEND=Agg` and use `--no-plots` with the example script.
- **Slow estimation on very large samples** — the likelihood is a pure Python
  loop; a few thousand observations take a few seconds.  Reduce `K` or the
  number of multistarts if you need faster turnaround.

## Example

```bash
python examples/basic_example.py --no-plots
```

## Version

- Current version: 0.2.0
- Python compatibility: 3.8+
- License: MIT (see `LICENSE`)
