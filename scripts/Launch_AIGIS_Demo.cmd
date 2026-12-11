@echo off
python -m aigis.gui.cli --demo --open-browser
if errorlevel 1 (
  echo Install Python 3.11 and AIGIS with the gui extra first. See docs/gui.md.
  pause
)
