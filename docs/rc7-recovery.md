# Restore RC7 Fusion independently

The historical CPU release is [v0.4.0rc7](https://github.com/bokang-shi/AIGIS/tree/v0.4.0rc7). Its annotated tag is `210629ff9520461332f1275f7487cb89ddd01609`. The release commit is `0c57e665655b0a78593f4b43f9e981c67af96b74` and its Git tree is `490103c83d7bc1a117a9bc25f341ef72aed7097e`.

## Restore from source

Use an empty destination and Python 3.11. Keep the Phase XV checkout and environments in place. From a clone with the release tag, run the following commands in Bash.

```bash
git rev-parse 'v0.4.0rc7^{commit}'
git worktree add --detach ../AIGIS-RC7 v0.4.0rc7
cd ../AIGIS-RC7
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install '.[gui,fusion]'
```

The [tagged file manifest](https://github.com/bokang-shi/AIGIS/blob/v0.4.0rc7/src/aigis/fusion/bundles.json) identifies the 31 installed model files. Use the authorised private `fusion-bg-01.zip`, 1,824,134,744 bytes, SHA-256 `ed0277f15d55e797fb3bf96426e32f0f1b39c68e6fb548ecd54f6505cc4b28d8`. Set `RC7_ARCHIVE` to that file and `RC7_MODEL` to a fresh private output directory.

```bash
aigis fusion install "$RC7_ARCHIVE" --model-dir "$RC7_MODEL"
aigis fusion verify --model-dir "$RC7_MODEL"
aigis fusion predict --model-dir "$RC7_MODEL" --smiles 'CC(=O)Oc1ccccc1C(=O)O' --top-k 10
aigis-gui --fusion "$RC7_MODEL" --open-browser
```

## Existing private Windows recovery kit

The kit includes `restore_rc7.py`, `inventory-rc7.json`, `requirements-rc7.txt`, the distribution wheel under `dist`, the model ZIP and the launcher. Preserve the relative path to the shared offline dependency wheels at `../v0.4.0rc5/wheels`. From the version directory, verify an existing installation as follows.

```powershell
.\env\Scripts\python.exe -I -B .\restore_rc7.py verify
.\Launch_AIGIS_RC7.cmd
```

For an offline rebuild, place a copy of the kit and its shared wheel directory in a fresh private location with the same relative layout. Leave `env` and `installed` absent in the new copy. Run `py -3.11 -I -B .\restore_rc7.py restore` there, then repeat the verification above. The restore helper checks the offline hashes, installs the pinned wheel and verifies the model. It refuses to replace an existing environment.

The launcher can run Fusion alone. If separate compatible models are installed, it offers those earlier tasks too. To return to Phase XV, activate the research GPU environment and use `aigis-xv` with its own resource root. Neither switch requires training.
