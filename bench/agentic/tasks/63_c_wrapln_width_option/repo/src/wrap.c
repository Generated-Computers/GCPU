#include <ctype.h>
#include <stdlib.h>
#include <string.h>

#include "wrap.h"

struct state {
    FILE *out;
    int width;
    const char *prefix;
    size_t plen;
    size_t col;      /* length of the current output line; 0 = no line started */
    int started;     /* a word has been written (so a paragraph break needs a separator) */
};

static void emit_word(struct state *st, const char *w, size_t len)
{
    if (st->col == 0) {
        fputs(st->prefix, st->out);
        st->col = st->plen;
    } else if (st->col + 1 + len <= (size_t)st->width) {
        putc(' ', st->out);
        st->col++;
    } else {
        putc('\n', st->out);
        fputs(st->prefix, st->out);
        st->col = st->plen;
    }
    fwrite(w, 1, len, st->out);
    st->col += len;
    st->started = 1;
}

static void paragraph_break(struct state *st)
{
    if (st->col > 0) {
        fputs("\n\n", st->out);
        st->col = 0;
    }
}

int wrap_stream(FILE *in, FILE *out, int width, const char *prefix)
{
    struct state st = { out, width, prefix, strlen(prefix), 0, 0 };
    char *word = NULL;
    size_t wlen = 0, wcap = 0;
    int newlines = 0;   /* newlines seen since the last word */
    int c;

    while ((c = getc(in)) != EOF) {
        if (!isspace(c)) {
            if (wlen + 1 >= wcap) {
                size_t ncap = wcap ? wcap * 2 : 64;
                char *nw = realloc(word, ncap);

                if (nw == NULL) {
                    free(word);
                    return -1;
                }
                word = nw;
                wcap = ncap;
            }
            word[wlen++] = (char)c;
            continue;
        }
        if (wlen > 0) {
            if (newlines >= 2 && st.started)
                paragraph_break(&st);
            emit_word(&st, word, wlen);
            wlen = 0;
            newlines = 0;
        }
        if (c == '\n')
            newlines++;
    }
    if (wlen > 0) {
        if (newlines >= 2 && st.started)
            paragraph_break(&st);
        emit_word(&st, word, wlen);
    }
    if (st.col > 0)
        putc('\n', out);
    free(word);
    return ferror(in) ? -1 : 0;
}
