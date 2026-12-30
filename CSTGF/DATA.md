# Data sources

All inputs are local. Run `python run_sagin.py --check` here to verify the 47 archived files, the GPS manifest, the simulation basis and the code. The check accepts LF or CRLF in text files and verifies compressed files byte for byte.

| Input | Files | Use |
| --- | ---: | --- |
| `data/cirt.440` to `data/cirt.467` | 28 | UTC minus UTC(k) and publication dates |
| [Iridium-NEXT elements](data/iridium.tle) | 1 | 80 satellites with element epochs on days 335 and 336 of 2026 |
| `data/gps/*MO.crx.gz` | 12 | C1C observations at six stations |
| `data/gps/*MN.rnx.gz` | 2 | Broadcast navigation messages |
| `data/gps/*ORB.SP3.gz` | 2 | IGS final orbits at 15-minute intervals |
| `data/*CLK.CLK.gz` and `data/gps/*CLK.CLK.gz` | 2 | IGS final clocks at 30-second intervals |

## Reproducing the experiments

- **Clocks.** The retrospective replay ends at issue 466. Forecasts use laboratories selected through issue 456 and run through issue 467.
- **Graphs.** [inputs.py](code/inputs.py) combines the archived orbits with eight ground sites and four aerial platforms. Keep the original elements and [eigenvectors](fixtures/modes.npz) to reproduce the graphs and basis orientations. The basis contains no trained weights.
- **GPS.** The [manifest](data/gps/sources.json) lists URLs and checksums for 1 January 2024 (calibration) and 2 January (evaluation). Keep the first clock file in `data/` for the station-clock check. The other 17 files belong in `data/gps/`.

## Attribution

We credit the BIPM and its contributing laboratories for [Circular T](https://www.bipm.org/en/time-ftp/circular-t) and the [archived bulletins](https://webtai.bipm.org/ftp/pub/tai/Circular-T/cirt/). See the [BIPM terms](https://www.bipm.org/en/copyright), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) and [Time Department guidance](https://www.bipm.org/en/time-ftp) on third-party rights. No endorsement is implied.

[CelesTrak](https://celestrak.org/NORAD/elements/) supplied the orbital elements. See its [usage policy](https://celestrak.org/usage-policy.php).

We acknowledge the [International GNSS Service](https://igs.org/), its analysis centres, station operators and sponsors, and the [BKG GNSS Data Center](https://igs.bkg.bund.de/). The stations are BRST (IGN), BRUX (ROB), DYNG (CNES), MATE (ASI-egeos), VILL (ESA/ESOC) and WTZR (BKG-GOWettzell). See the [IGS terms](https://connect.igs.org/wp-content/uploads/2020/09/IGS-Data-and-Product-Disclaimer-and-Terms-of-Use-200805.pdf) and [week 2295 report](https://files.igs.org/pub/mail/igsreport/2024-January/029711.html).

Cite the providers and check their terms before redistribution. This package grants no separate license to third-party data.
