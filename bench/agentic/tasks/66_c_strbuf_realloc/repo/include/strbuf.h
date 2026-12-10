/* strbuf: a growable, always NUL-terminated string buffer. */
#ifndef STRBUF_H
#define STRBUF_H

#include <stddef.h>

/* Invariants: when cap == 0, data is NULL and len is 0; otherwise data points to cap bytes,
 * len < cap and data[len] == '\0'.
 *
 * Any call that adds to the buffer (sb_reserve, sb_append*, sb_putc) may realloc `data`, so pointers into
 * sb->data are invalidated by every such call: remember offsets (sb->len) instead of pointers. */
typedef struct {
    char *data;
    size_t len;
    size_t cap;
} strbuf;

/* Initialise an empty buffer (allocates nothing). */
void sb_init(strbuf *sb);

/* Make sure at least `extra` more bytes plus the terminating NUL fit without another reallocation, i.e. afterwards
 * cap >= len + extra + 1. Returns 0, or -1 if memory cannot be allocated (the buffer is unchanged then). */
int sb_reserve(strbuf *sb, size_t extra);

/* Append the first n bytes of s / the NUL-terminated string s / one character. Return 0 or -1 (out of memory). */
int sb_appendn(strbuf *sb, const char *s, size_t n);
int sb_append(strbuf *sb, const char *s);
int sb_putc(strbuf *sb, char c);

/* Append printf-style formatted text. Returns 0, or -1 on a formatting or allocation error. */
int sb_appendf(strbuf *sb, const char *fmt, ...);

/* Return the contents as a malloc'd NUL-terminated string (never NULL except on allocation failure; "" for an
 * empty buffer) that the caller must free, and reset sb to the empty state. */
char *sb_detach(strbuf *sb);

/* Free the contents and reset sb to the empty state. */
void sb_free(strbuf *sb);

#endif
