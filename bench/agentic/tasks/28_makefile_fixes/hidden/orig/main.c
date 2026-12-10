#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "wordfreq.h"

static void usage(void)
{
    fprintf(stderr, "usage: wordfreq [-n N] [FILE...]\n");
}

int main(int argc, char **argv)
{
    long top = 10;
    int i = 1;
    struct wf_table t;

    if (i + 1 < argc && strcmp(argv[i], "-n") == 0) {
        char *end;
        top = strtol(argv[i + 1], &end, 10);
        if (*end || top < 1) {
            usage();
            return 2;
        }
        i += 2;
    }
    wf_init(&t);
    if (i == argc) {
        wf_count_stream(&t, stdin);
    }
    for (; i < argc; i++) {
        FILE *f = fopen(argv[i], "r");
        if (!f) {
            perror(argv[i]);
            wf_free(&t);
            return 1;
        }
        wf_count_stream(&t, f);
        fclose(f);
    }
    wf_sort(&t);
    for (size_t k = 0; k < t.len && (long)k < top; k++)
        printf("%d %s\n", t.entries[k].count, t.entries[k].word);
    wf_free(&t);
    return 0;
}
