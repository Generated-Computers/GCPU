/* wcount - print the most frequent words of the input. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "ht.h"
#include "words.h"

struct buf {
    char *data;
    size_t len, cap;
};

/* Appends the whole stream to b, followed by a newline. b->data always has one spare byte. */
static int slurp(FILE *fp, struct buf *b)
{
    for (;;) {
        size_t n;

        if (b->cap - b->len < 4096 + 2) {
            size_t ncap = b->cap ? b->cap * 2 : 65536;
            char *nd = realloc(b->data, ncap);

            if (nd == NULL)
                return -1;
            b->data = nd;
            b->cap = ncap;
        }
        n = fread(b->data + b->len, 1, 4096, fp);
        b->len += n;
        if (n < 4096)
            break;
    }
    b->data[b->len++] = '\n';
    return ferror(fp) ? -1 : 0;
}

static int by_count_then_word(const void *a, const void *b)
{
    const ht_entry_t *x = a, *y = b;

    if (x->value != y->value)
        return x->value > y->value ? -1 : 1;
    return strcmp(x->key, y->key);
}

int main(int argc, char **argv)
{
    long top = 10;
    int opt;
    struct buf in = { NULL, 0, 0 };
    ht_t *counts;
    size_t pos = 0, n, i;
    char *w;
    long total = 0;
    ht_entry_t *entries;

    while ((opt = getopt(argc, argv, "n:")) != -1) {
        if (opt == 'n') {
            char *end;

            top = strtol(optarg, &end, 10);
            if (*end != '\0' || top < 0) {
                fprintf(stderr, "wcount: invalid count '%s'\n", optarg);
                return 2;
            }
        } else {
            fprintf(stderr, "usage: wcount [-n N] [FILE...]\n");
            return 2;
        }
    }
    if (optind == argc) {
        if (slurp(stdin, &in) != 0) {
            perror("stdin");
            return 1;
        }
    }
    for (; optind < argc; optind++) {
        FILE *fp = fopen(argv[optind], "r");

        if (fp == NULL || slurp(fp, &in) != 0) {
            perror(argv[optind]);
            return 1;
        }
        fclose(fp);
    }

    counts = ht_new();
    if (counts == NULL) {
        perror("wcount");
        return 1;
    }
    while ((w = next_word(in.data, in.len, &pos)) != NULL) {
        ht_inc(counts, w, 1);
        total++;
    }

    n = ht_len(counts);
    entries = malloc((n ? n : 1) * sizeof *entries);
    if (entries == NULL) {
        perror("wcount");
        return 1;
    }
    i = 0;
    pos = 0;
    while (i < n && ht_next(counts, &pos, &entries[i]))
        i++;
    n = i;
    qsort(entries, n, sizeof *entries, by_count_then_word);
    for (i = 0; i < n && (top == 0 || i < (size_t)top); i++)
        printf("%7ld %s\n", entries[i].value, entries[i].key);
    printf("-- %zu distinct words, %ld total\n", ht_len(counts), total);

    free(entries);
    ht_free(counts);
    free(in.data);
    return 0;
}
