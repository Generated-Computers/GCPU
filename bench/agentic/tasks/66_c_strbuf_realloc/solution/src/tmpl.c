#include "tmpl.h"

#include <ctype.h>
#include <stdlib.h>
#include <string.h>

static char *dup_range(const char *s, size_t n)
{
    char *p = malloc(n + 1);
    if (p) {
        memcpy(p, s, n);
        p[n] = '\0';
    }
    return p;
}

/* Value of the variable whose name is the NUL-terminated `name`, or NULL. The last definition wins. */
static const char *lookup(const struct tmpl_var *vars, size_t nvars, const char *name)
{
    for (size_t i = nvars; i-- > 0;)
        if (strcmp(vars[i].name, name) == 0)
            return vars[i].value;
    return NULL;
}

static int filter_is(const char *f, size_t flen, const char *name)
{
    return flen == strlen(name) && memcmp(f, name, flen) == 0;
}

int tmpl_expand(const char *src, const struct tmpl_var *vars, size_t nvars, strbuf *out, char **bad)
{
    const char *p = src;

    *bad = NULL;
    for (;;) {
        const char *open = strstr(p, "{{");
        const char *close = open ? strstr(open + 2, "}}") : NULL;
        if (!close)
            return sb_append(out, p);
        if (sb_appendn(out, p, (size_t)(open - p)) < 0)
            return -1;

        const char *name = open + 2;
        const char *bar = memchr(name, '|', (size_t)(close - name));
        size_t nlen = (size_t)((bar ? bar : close) - name);
        const char *filter = bar ? bar + 1 : close;
        size_t flen = (size_t)(close - filter);
        char *key = dup_range(name, nlen);
        if (!key)
            return -1;
        const char *value = lookup(vars, nvars, key);
        free(key);
        int rc;

        if (!value) {
            rc = -2;
        } else if (!bar) {
            rc = sb_append(out, value);
        } else if (filter_is(filter, flen, "upper")) {
            size_t start = out->len; /* an offset: the append may move out->data */
            rc = sb_append(out, value);
            for (size_t i = start; rc == 0 && i < out->len; i++)
                out->data[i] = (char)toupper((unsigned char)out->data[i]);
        } else if (filter_is(filter, flen, "quote")) {
            rc = sb_appendf(out, "\"%s\"", value);
        } else if (filter_is(filter, flen, "len")) {
            rc = sb_appendf(out, "%zu", strlen(value));
        } else {
            rc = -2;
        }
        if (rc == -2) {
            *bad = dup_range(name, (size_t)(close - name));
            return -1;
        }
        if (rc < 0)
            return -1;
        p = close + 2;
    }
}
