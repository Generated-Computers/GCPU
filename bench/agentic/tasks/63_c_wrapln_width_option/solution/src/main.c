#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "wrap.h"

#define DEFAULT_WIDTH 72
#define MIN_WIDTH 10
#define MAX_WIDTH 200

static void usage(FILE *fp)
{
    fprintf(fp,
            "usage: wrapln [-w WIDTH] [-p PREFIX] [FILE...]\n"
            "Re-wraps the paragraphs of the input (files or stdin) to lines of at most WIDTH characters.\n"
            "  -w WIDTH   maximum line width, %d..%d (default %d)\n"
            "  -p PREFIX  start every output line with PREFIX (counts towards the width)\n"
            "  -h         show this help and exit\n", MIN_WIDTH, MAX_WIDTH, DEFAULT_WIDTH);
}

/* Parses a whole decimal number in [MIN_WIDTH, MAX_WIDTH]; returns -1 if s is anything else. */
static int parse_width(const char *s)
{
    long v = 0;

    if (*s == '\0')
        return -1;
    for (; *s; s++) {
        if (*s < '0' || *s > '9')
            return -1;
        v = v * 10 + (*s - '0');
        if (v > MAX_WIDTH)
            return -1;
    }
    return v < MIN_WIDTH ? -1 : (int)v;
}

int main(int argc, char **argv)
{
    const char *prefix = "";
    int width = DEFAULT_WIDTH;
    int opt;
    int rc = 0;

    while ((opt = getopt(argc, argv, "w:p:h")) != -1) {
        switch (opt) {
        case 'w':
            width = parse_width(optarg);
            if (width < 0) {
                fprintf(stderr, "wrapln: invalid width '%s'\n", optarg);
                return 2;
            }
            break;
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
        return wrap_stream(stdin, stdout, width, prefix) == 0 ? 0 : 1;
    for (; optind < argc; optind++) {
        FILE *fp = fopen(argv[optind], "r");

        if (fp == NULL) {
            perror(argv[optind]);
            rc = 1;
            continue;
        }
        if (wrap_stream(fp, stdout, width, prefix) != 0) {
            fprintf(stderr, "wrapln: error reading %s\n", argv[optind]);
            rc = 1;
        }
        fclose(fp);
    }
    return rc;
}
