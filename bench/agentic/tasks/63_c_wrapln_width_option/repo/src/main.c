#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "wrap.h"

#define WIDTH 72

static void usage(FILE *fp)
{
    fprintf(fp,
            "usage: wrapln [-p PREFIX] [FILE...]\n"
            "Re-wraps the paragraphs of the input (files or stdin) to lines of at most %d characters.\n"
            "  -p PREFIX  start every output line with PREFIX (counts towards the width)\n"
            "  -h         show this help and exit\n", WIDTH);
}

int main(int argc, char **argv)
{
    const char *prefix = "";
    int opt;
    int rc = 0;

    while ((opt = getopt(argc, argv, "p:h")) != -1) {
        switch (opt) {
        case 'p':
            prefix = optarg;
            break;
        case 'h':
            usage(stdout);
            return 0;
        default:
            usage(stderr);
            return 2;
        }
    }

    if (optind == argc)
        return wrap_stream(stdin, stdout, WIDTH, prefix) == 0 ? 0 : 1;
    for (; optind < argc; optind++) {
        FILE *fp = fopen(argv[optind], "r");

        if (fp == NULL) {
            perror(argv[optind]);
            rc = 1;
            continue;
        }
        if (wrap_stream(fp, stdout, WIDTH, prefix) != 0) {
            fprintf(stderr, "wrapln: error reading %s\n", argv[optind]);
            rc = 1;
        }
        fclose(fp);
    }
    return rc;
}
