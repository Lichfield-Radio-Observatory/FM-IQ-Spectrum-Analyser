# FM IQ Spectrum Analyser

**Analyses FM IQ recordings and plots their spectrum: RF spectrum, waterfall, tuned channel, FM multiplex (pilot, stereo, RDS) and audio.**

Part of the [Lichfield Radio Observatory](https://github.com/Lichfield-Radio-Observatory) software collection.
Author: Andrew Thornett · Website: [astronomy.me.uk](https://astronomy.me.uk) · Contact: **contact@astronomy.me.uk**

Current version: **V1.1 BETA (9 December 2026)** · Platform: **Windows 10 and Windows 11** (GNU Radio 3.10 for the GRC editions)

---

## ⚠️ BETA software – disclaimer

FM IQ Spectrum Analyser is amateur-produced software and is kept permanently in beta. It comes with **no guarantees of any kind**: no guarantee that it works correctly or that its results are right, and no guarantee of security. The author accepts **no liability for any damage or loss**, however caused, from using it. **Use it at your own risk.**

Please report any problems you find to **contact@astronomy.me.uk**.

## Licence

Copyright © 2026 Andrew Thornett.

FM IQ Spectrum Analyser is free software: you can redistribute it and/or modify it under the terms of the **GNU Affero General Public License, version 3 or (at your option) any later version (AGPL-3.0-or-later)**, as published by the Free Software Foundation. It is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. The full licence is in [LICENSE](LICENSE).

## What it does

FM IQ Spectrum Analyser processes an FM IQ recording and plots its spectrum on the screen. You choose the file after the program opens; the file settings are detected automatically and can be edited.

| Area | Features |
| --- | --- |
| Input files | WAV / RF64 IQ from SDR#, HDSDR, SDRuno and SDR Console; SDRangel `.sdriq`; SigMF; raw files from GQRX, rtl_sdr, HackRF and GNU Radio |
| Displays | RF spectrum, waterfall, tuned channel, demodulated FM multiplex (pilot, stereo, RDS) and audio spectrum |
| FM | Broadcast or narrowband FM demodulation |
| Output | Audio playback, whole-file report, audio export as WAV, results archive |

Each edition has its own manual (HTML), which is in the download and also opens from the program's Manual button.

## Download and install (Windows 10 / 11)

Download this repository (green **Code** button > **Download ZIP**) and unzip it anywhere, for example into `D:\FM IQ Spectrum Analyser\`.

**Standalone edition** (no GNU Radio needed – Python with numpy and matplotlib)

1. If you do not already have radioconda or Miniforge, install Python 3 from [python.org](https://www.python.org) (tick "Add python.exe to PATH") and double-click `FM_IQ_Spectrum_Analyser_V1.1_Standalone\Install_FM_IQ_Spectrum_Analyser.bat`.
2. Double-click `FM_IQ_Spectrum_Analyser_V1.1_Standalone\Run_FM_IQ_Spectrum_Analyser.bat` (or drag an IQ file onto it to open that file).

**GNU Radio Companion editions**

1. Install GNU Radio 3.10 for Windows with radioconda.
2. Open `FM_IQ_Spectrum_Analyser_V1.1_GRC\FM_IQ_Spectrum_Analyser_091226.grc` in GNU Radio Companion and press Execute (F6), then choose your IQ file and confirm the settings. All the Python is embedded in the flowgraph.
3. `FM_IQ_Spectrum_Analyser_V1.1_SmallBlocks\FM_IQ_Spectrum_Analyser_SmallBlocks_091226.grc` is the same processing built from small blocks, showing the connections, for teaching.

## Contents

| Folder or file | What it is |
| --- | --- |
| `FM_IQ_Spectrum_Analyser_V1.1_Standalone` | Standalone edition (Python program, start-up and install batch files, manual) |
| `FM_IQ_Spectrum_Analyser_V1.1_GRC` | GNU Radio Companion edition and its manual |
| `FM_IQ_Spectrum_Analyser_V1.1_SmallBlocks` | GNU Radio Companion edition built from small blocks, and its manual |
| `Test_IQ_file` | Test recording: 4 s synthetic stereo FM station with RDS, 250 ksps 16-bit, 98.5 MHz, 1 kHz test tone |
| `README_091226.txt` | Package notes and version history |
| `LICENSE` | GNU AGPL-3.0 |

## Version history

| Version | Date | Changes |
| --- | --- | --- |
| V1.0 | 28/11/2026 | First release. |
| V1.1 | 09/12/2026 | Software declared permanently BETA. Disclaimer added to the programs, manuals and reports; problem reports go to contact@astronomy.me.uk. GNU Radio editions use the modern Throttle block (`blocks_throttle2`). |
