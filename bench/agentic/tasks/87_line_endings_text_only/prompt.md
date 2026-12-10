The line endings in this repo are a mess (I work on Windows, a colleague on Linux, and some editors mixed them up). Please clean them up across the whole repo, every folder including dot files, with these rules:

- Binary files must not be touched at all. A file counts as binary if it contains a zero byte anywhere, whatever its extension (e.g. the images in `assets\`).
- `.bat` and `.cmd` files (any capitalization of the extension, e.g. `deploy.CMD`) must end up with CRLF on every line: a lone LF becomes CRLF, lines that already end in CRLF stay as they are.
- Every other file gets Unix line endings: each CRLF becomes LF.

Nothing else may change: don't add or remove a UTF-8 BOM, don't add or remove the newline at the end of a file, keep each file's encoding as it is (there's an old Latin-1 file in `data\`, so don't re-encode anything), leave stray CR characters that aren't followed by LF alone, and don't rename, move or delete anything. Use PowerShell or bash, whatever you prefer.
