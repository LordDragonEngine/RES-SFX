# AI Sound Effects Management System

A local, two-part AI Sound Effects pipeline and dark-mode desktop browser designed for lossless `.wav` archiving and instant drag-and-drop into DaVinci Resolve, Premiere Pro, or Reaper.

## Folder Structure

```text
Audiolibary/
├── requirements.txt      # Python dependencies
├── database.py           # SQLite + FTS5 index & lossless RIFF INFO / BWF metadata writer
├── ingest.py             # Part 1: Local LAION-CLAP AI classifier & lossless ingest CLI
├── sfx_browser.py        # Part 2: PySide6 dark-mode browser, waveform & drag-and-drop GUI
└── README.md             # Setup & usage guide
```

When you run `ingest.py` targeting a library folder (e.g. `D:\SFX_Library` or `Z:\Media\SFX_Library` on a NAS), it creates:

```text
SFX_Library/
├── sfx_library.db        # Portable SQLite + FTS5 database (relative paths)
├── Impacts/
│   └── Impacts_Heavy_Metal_Crash_001.wav
├── Foley/
├── Nature/
├── Vehicles/
├── UI/
├── SciFi/
├── Ambience/
├── Weapons/
├── Animals/
└── Human/
```

## Setup

1. Create and activate a virtual environment:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
2. Install dependencies:
   ```powershell
   pip install -r requirements.txt
   ```
   *(Optional GPU acceleration: install the CUDA build of PyTorch from https://pytorch.org/get-started/locally/ before running `pip install -r requirements.txt`.)*

## Usage

### Part 1: Ingest Raw `.wav` Files (`ingest.py`)
Local drive:
```powershell
python ingest.py "C:\Downloads\Messy_Raw_SFX" "D:\SFX_Library"
```

Mounted NAS / network share (mapped drive letter or UNC path):
```powershell
python ingest.py "C:\Downloads\Messy_Raw_SFX" "Z:\Production\SFX_Library"
# or UNC path:
python ingest.py "C:\Downloads\Messy_Raw_SFX" "\\NAS\Media\SFX_Library"
```

Preview classification without copying files:
```powershell
python ingest.py "C:\Downloads\Messy_Raw_SFX" "D:\SFX_Library" --dry-run
```

### Part 2: Launch the Desktop Browser (`sfx_browser.py`)
```powershell
python sfx_browser.py "D:\SFX_Library"
```
Or launch without arguments and click **Open Library...** to select any local or NAS library folder containing `sfx_library.db`.

- **Search**: Type in the top bar for instant FTS5 prefix matching across filenames, categories, AI descriptions, and custom tags.
- **Audition**: Click any row to load its waveform; double-click or press `Space` to Play/Pause; click/drag on the waveform to scrub; toggle **Loop** for ambiences.
- **Drag-and-Drop**: Drag any row from the table—or drag the **Drag to Timeline** pill—straight onto a timeline in DaVinci Resolve, Premiere Pro, Reaper, or Windows Explorer.
- **Edit Tags**: Edit the comma-separated tags at the bottom and click **Save Tags** (or press `Enter`) to update SQLite & FTS5 immediately.
