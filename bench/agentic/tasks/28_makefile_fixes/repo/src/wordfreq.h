#ifndef WORDFREQ_H
#define WORDFREQ_H

#include <stddef.h>
#include <stdio.h>

#define WF_MAX_WORD 64

struct wf_entry {
    char word[WF_MAX_WORD];
    int count;
};

struct wf_table {
    struct wf_entry *entries;
    size_t len;
    size_t cap;
};

void wf_init(struct wf_table *t);
void wf_free(struct wf_table *t);
int wf_add(struct wf_table *t, const char *word);
int wf_count_stream(struct wf_table *t, FILE *in);
void wf_sort(struct wf_table *t);

#endif
