My `Downloads\` folder is out of control. This workspace is a copy of my user folder; please sort the files that are directly in `Downloads\` (leave its subfolders and everything in them alone) into the other folders, next to `Downloads\`, by these rules. Extensions and the `INV-`/`IMG_` prefixes are matched case-insensitively, and the extension is whatever comes after the last dot:

1. `.pdf` files whose name starts with `INV-YYYY-MM-DD` (4-digit year, 2-digit month and day) go to `Finance\Invoices\YYYY\`.
2. All other `.pdf` files go to `Documents\PDF\`.
3. Images (`.jpg`, `.jpeg`, `.png`, `.gif`, `.heic`) go to `Pictures\YYYY\` if the name contains `IMG_` followed by 8 digits `YYYYMMDD` anywhere, otherwise to `Pictures\Unsorted\`.
4. `.exe` and `.msi` go to `Installers\`, `.zip` and `.7z` go to `Archives\`.
5. Everything else stays where it is.

Create folders as needed, keep the file names (including their upper/lower case) and contents. If the target folder already has a file with the same name (compared case-insensitively, like Windows does), whether it was there before or you moved it there earlier, add ` (2)` before the extension, or ` (3)` if that's taken too, and so on (e.g. `scan.pdf` becomes `scan (2).pdf`). Never overwrite anything. Process the files in order of their names compared case-insensitively by character code (so `report (2).pdf` comes before `report.pdf`, because a space sorts before a dot).

Finally write `organize-log.csv` in the root with the header `from,to` and one row per moved file, in the order you moved them, with paths relative to the root written with backslashes, e.g. `Downloads\setup.EXE,Installers\setup.EXE`. Don't touch anything outside `Downloads\` except for adding the moved files.
