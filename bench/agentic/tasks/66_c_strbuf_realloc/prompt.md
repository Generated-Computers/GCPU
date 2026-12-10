`make test` fails in our template tool (tests/test_strbuf.c), and `build/tmpl` corrupts its output or crashes as soon as a template is more than a few lines long. Besides that we've seen two more symptoms that may or may not be the same bug:

- `{{msg|quote}}` prints garbage (or nothing at all) when the value is long, a few hundred characters or more;
- on long templates like `examples/items.tmpl` (`build/tmpl -D a=1 -D who=the-quick-brown-fox-jumps-over-the-lazy-dog-again-and-again examples/items.tmpl`) the odd `{{who|upper}}` value somewhere in the middle of the output comes out not upper-cased.

Please fix the string buffer implementation (`src/strbuf.c`) and any code that uses it incorrectly, following the rules documented in `include/strbuf.h`. Don't change the public API in `include/strbuf.h` and `include/tmpl.h`; `make` and `make test` must pass.
