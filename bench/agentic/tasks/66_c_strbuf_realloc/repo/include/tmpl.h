/* tmpl: expand {{name}} placeholders in a template. */
#ifndef TMPL_H
#define TMPL_H

#include <stddef.h>

#include "strbuf.h"

struct tmpl_var {
    const char *name;
    const char *value;
};

/* Expand the template `src`, appending the result to `out` (whatever `out` already holds is kept).
 *
 *   {{name}}        the value of variable `name` (the last definition wins)
 *   {{name|upper}}  the value with ASCII letters upper-cased
 *   {{name|quote}}  the value in double quotes
 *   {{name|len}}    the length of the value in bytes, in decimal
 *
 * A "{{" without a closing "}}" is copied literally, like all other text.
 * Returns 0 on success. Returns -1 for an undefined variable or an unknown filter, with *bad set to a malloc'd copy
 * of the placeholder's contents (e.g. "nmae" or "name|lower") that the caller must free; and -1 with *bad set to NULL
 * when memory runs out. */
int tmpl_expand(const char *src, const struct tmpl_var *vars, size_t nvars, strbuf *out, char **bad);

#endif
