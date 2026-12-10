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

Create a new project.

| argument | description |
| --- | --- |
| `NAME` | project name |
| `--template TEMPLATE` | starter template (default: `basic`) |

### `devtool build`

Build the site.

| argument | description |
| --- | --- |
| `-o, --output DIR` | output directory (default: `public`) |
| `-j, --jobs N` | number of parallel workers (default: `4`) |

### `devtool serve`

Serve the built site locally.

| argument | description |
| --- | --- |
| `--port PORT` | port to listen on (default: `8000`) |
<!-- END CLI REFERENCE -->

## License

MIT
