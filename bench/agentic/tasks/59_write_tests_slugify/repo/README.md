# textkit

Text helpers used by the blog engine:

* `textkit.slugify(text, max_length=50, separator="-")` and `textkit.unique_slug(text, existing, ...)`
  (`textkit/slug.py`): URL slugs for post titles.
* `textkit.wrap(text, width=72)` and `textkit.shorten(text, width, placeholder="...")` (`textkit/wrap.py`).

Tests: `python3 -m unittest discover -s tests`.
