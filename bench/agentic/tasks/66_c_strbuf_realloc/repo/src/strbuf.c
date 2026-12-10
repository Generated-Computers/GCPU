#include "strbuf.h"

#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define SB_MIN_CAP 16

void sb_init(strbuf *sb)
{
    sb->data = NULL;
    sb->len = 0;
    sb->cap = 0;
}

int sb_reserve(strbuf *sb, size_t extra)
{
    size_t need = sb->len + extra;
    if (need <= sb->cap)
        return 0;
    size_t ncap = sb->cap ? sb->cap * 2 : SB_MIN_CAP;
    char *p = realloc(sb->data, ncap);
    if (!p)
        return -1;
    sb->data = p;
    sb->cap = ncap;
    return 0;
}

int sb_appendn(strbuf *sb, const char *s, size_t n)
{
    if (sb_reserve(sb, n) < 0)
        return -1;
    memcpy(sb->data + sb->len, s, n);
    sb->len += n;
    sb->data[sb->len] = '\0';
    return 0;
}

int sb_append(strbuf *sb, const char *s)
{
    return sb_appendn(sb, s, strlen(s));
}

int sb_putc(strbuf *sb, char c)
{
    return sb_appendn(sb, &c, 1);
}

int sb_appendf(strbuf *sb, const char *fmt, ...)
{
    va_list ap;
    size_t avail = sb->cap - sb->len;

    va_start(ap, fmt);
    int n = vsnprintf(sb->cap ? sb->data + sb->len : NULL, avail, fmt, ap);
    if (n < 0) {
        va_end(ap);
        return -1;
    }
    if ((size_t)n >= avail) {
        /* did not fit: grow and format again */
        if (sb_reserve(sb, (size_t)n) < 0) {
            va_end(ap);
            return -1;
        }
        vsnprintf(sb->data + sb->len, sb->cap - sb->len, fmt, ap);
    }
    va_end(ap);
    sb->len += (size_t)n;
    return 0;
}

char *sb_detach(strbuf *sb)
{
    char *s = sb->data;
    if (!s) {
        s = malloc(1);
        if (s)
            s[0] = '\0';
    }
    sb_init(sb);
    return s;
}

void sb_free(strbuf *sb)
{
    free(sb->data);
    sb_init(sb);
}
