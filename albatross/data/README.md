# Data shipped with Albatross

## Target series

Examples of the format of the **Target variable** input. `Java_saobs.txt` is the target
of the Java case study of the paper; the target of the Lake Como case study is not
distributed, as the terms of use of APGD do not allow it.

| File | Content | Source |
|---|---|---|
| `Java_saobs.txt` | Monthly area-mean precipitation over the island of Java (mm/month), 1981-2010 | SA-OBS v2.0 (BMKG / KNMI) |
| `target_template.txt` | Synthetic monthly series, 1991-2020, with missing values in the last months | none (format template only) |

`Java_saobs.txt` is derived from SA-OBS and is subject to the terms of use of its provider.

## Target file format

Plain text:

1. first line: free-text description;
2. second line: first and last year of the record, separated by a space;
3. one line per year with the twelve monthly values, January to December, separated by
   spaces or tabs.

Incomplete years are completed with `NaN` or a missing-value code (<= -99). Seasons with
missing months are excluded from the analysis and listed in the run configuration.

## Climate indices

The other files are monthly climate indices used for phase conditioning, in the same
format: `NINO 3.4`, `NINO 12` (shown as `NINO 1+2` in the service), `SOI`, `DMI`, `NAO`, `AO`, `PNA`, `WP`,
`EAWR`, `SCA`, `QBO`. They are taken from NOAA (PSL and CPC). `PDO.txt` and `ONI.txt` are not selectable
in the service.
