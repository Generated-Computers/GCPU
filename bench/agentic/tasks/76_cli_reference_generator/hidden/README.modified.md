# devtool

`devtool` builds, previews and lints static sites.

```
pip install devtool
devtool init mysite --template blog
cd mysite && devtool build && devtool serve --open
```

## Configuration

Site settings live in `site.ini` in the project root (`[site]` section: `title`, `template`,
`base_url`). Command line options override the file.

## Command reference

<!-- BEGIN CLI REFERENCE -->
### `devtool init`

Create a new project skeleton.

| argument | description |
| --- | --- |
| `NAME` | name of the project directory |
| `--template {basic,blog,docs,shop}` | starter template (default: `basic`) |
| `--force` | overwrite an existing directory |

### `devtool build`

Build the site into the output directory.

| argument | description |
| --- | --- |
| `-o, --out-dir DIR` | output directory (default: `public`) |
| `-j, --jobs N` | number of parallel workers (default: `8`) |
| `--drafts` | also render pages marked as drafts |
| `--base-url BASE_URL` | URL the site will be served from |
| `--minify {none,html,all}` | what to minify (default: `html`) |

### `devtool serve`

Serve the built site locally.

| argument | description |
| --- | --- |
| `-p, --port PORT` | port to listen on (default: `8000`) |
| `--host HOST` | interface to bind (default: `127.0.0.1`) |
| `--root DIR` | directory to serve (default: `public`) |
| `--open` | open the site in a browser |

### `devtool lint`

Check content files for broken links and style problems.

| argument | description |
| --- | --- |
| `PATH` | file or directory to check |
| `--fix` | fix what can be fixed automatically |
| `-x, --exclude GLOB` | skip matching files |
| `--max-line-length N` | longest allowed line (default: `100`) |
| `--format {text,json}` | report format (default: `text`) |
| `--no-color` | disable colored output |

### `devtool clean`

Remove generated files.

| argument | description |
| --- | --- |
| `--dry-run` | only list what would be removed |
| `--cache-dir DIR` | cache directory to remove as well |
<!-- END CLI REFERENCE -->

## License

MIT
