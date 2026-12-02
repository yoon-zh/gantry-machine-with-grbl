## Start Python venv

### 1. Create the virtual environment
Open a terminal in your project folder and run:

```bash
python3 -m venv .venv
```

On Windows (Command Prompt or PowerShell), use `python` instead if `python3` is not found:

```bash
python -m venv .venv
```

This creates a `.venv` directory containing an isolated Python interpreter and `pip`.

### 2. Activate the virtual environment

* **macOS / Linux (bash / zsh):**
```bash
source .venv/bin/activate
```


* **Windows (Command Prompt):**
```cmd
.venv\Scripts\activate.bat
```


* **Windows (PowerShell):**
```powershell
.venv\Scripts\Activate.ps1
```


* **Git Bash (Windows):**
```bash
source .venv/Scripts/activate
```

Your prompt should show `(.venv)` once active. Verify with `which python` (macOS/Linux) or `where python` (Windows).

### 3. Deactivate when finished

Run:

```bash
deactivate
```
