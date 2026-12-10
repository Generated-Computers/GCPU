# WinTool

Small Windows utility. Development happens on Windows; the release build runs on the Linux CI agent.

## Build configuration

`build.ini` holds the project settings and the paths of the build scripts and assets (relative to the repo root).
The first CI step is `bash ci/check_paths.sh`, which checks that every path setting points to something that exists.

Keep `build.ini` with Windows (CRLF) line endings: the Windows installer tooling reads it too.
