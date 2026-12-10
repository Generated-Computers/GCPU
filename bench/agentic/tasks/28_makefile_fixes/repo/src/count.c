#include <ctype.h>
#include <stdlib.h>
#include <string.h>

#include "wordfreq.h"

void wf_init(struct wf_table *t)
{
    t->entries = NULL;
    t->len = t->cap = 0;
}

void wf_free(struct wf_table *t)
{
    free(t->entries);
    wf_init(t);
}

int wf_add(struct wf_table *t, const char *word)
{
    for (size_t i = 0; i < t->len; i++) {
        if (strcmp(t->entries[i].word, word) == 0) {
            t->entries[i].count++;
            return 0;
        }
    }
    if (t->len == t->cap) {
        size_t cap = t->cap ? t->cap * 2 : 64;
        struct wf_entry *e = realloc(t->entries, cap * sizeof *e);
        if (!e)
            return -1;
        t->entries = e;
        t->cap = cap;
    }
    strncpy(t->entries[t->len].word, word, WF_MAX_WORD - 1);
    t->entries[t->len].word[WF_MAX_WORD - 1] = '\0';
    t->entries[t->len].count = 1;
    t->len++;
    return 0;
}

int wf_count_stream(struct wf_table *t, FILE *in)
{
    char buf[WF_MAX_WORD];
    size_t n = 0;
    int c;
    while ((c = fgetc(in)) != EOF) {
        if (isalpha(c)) {
            if (n < WF_MAX_WORD - 1)
                buf[n++] = (char)tolower(c);
        } else if (n) {
            buf[n] = '\0';
            if (wf_add(t, buf))
                return -1;
            n = 0;
        }
    }
    if (n) {
        buf[n] = '\0';
        return wf_add(t, buf);
    }
    return 0;
}

static int cmp_entry(const void *a, const void *b)
{
    const struct wf_entry *x = a, *y = b;
    if (x->count != y->count)
        return y->count - x->count;
    return strcmp(x->word, y->word);
}

void wf_sort(struct wf_table *t)
{
    if (t->len)
        qsort(t->entries, t->len, sizeof t->entries[0], cmp_entry);
}
