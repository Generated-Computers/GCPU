#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "readline.h"
#include "split.h"

#define MAX_FIELDS 64   /* only the first MAX_FIELDS fields of a row can be selected */
#define MAX_SELECT 32

static void usage(FILE *fp)
{
    fprintf(fp,
            "usage: fieldcut [-d DELIM] -f LIST [FILE]\n"
            "  -d DELIM  field delimiter, one character (default: TAB)\n"
            "  -f LIST   comma-separated field numbers to print, 1..%d (e.g. 1,3)\n"
            "  -h        show this help\n", MAX_FIELDS);
}

/* Parses "1,3,2" into out[]; returns the number of entries or -1 on a malformed list. */
static int parse_list(const char *s, int *out, int max)
{
    int n = 0;

    while (*s) {
        char *end;
        long v = strtol(s, &end, 10);

        if (end == s || v < 1 || v > MAX_FIELDS || n == max)
            return -1;
        out[n++] = (int)v;
        if (*end == ',' && end[1] != '\0')
            s = end + 1;
        else if (*end == '\0')
            s = end;
        else
            return -1;
    }
    return n;
}

int main(int argc, char **argv)
{
    char delim = '\t';
    int sel[MAX_SELECT];
    int nsel = 0;
    int opt;
    FILE *fp = stdin;
    char *line;
    char *fields[MAX_FIELDS];

    while ((opt = getopt(argc, argv, "d:f:h")) != -1) {
        switch (opt) {
        case 'd':
            if (strlen(optarg) != 1) {
                fprintf(stderr, "fieldcut: the delimiter must be a single character\n");
                return 2;
            }
            delim = optarg[0];
            break;
        case 'f':
            nsel = parse_list(optarg, sel, MAX_SELECT);
            if (nsel <= 0) {
                fprintf(stderr, "fieldcut: invalid field list '%s'\n", optarg);
                return 2;
            }
            break;
        case 'h':
            usage(stdout);
            return 0;
        default:
            usage(stderr);
            return 2;
        }
    }
    if (nsel == 0) {
        usage(stderr);
        return 2;
    }
    if (optind < argc) {
        fp = fopen(argv[optind], "r");
        if (fp == NULL) {
            perror(argv[optind]);
            return 1;
        }
    }

    while ((line = read_line(fp)) != NULL) {
        int n = split_fields(line, delim, fields, MAX_FIELDS);

        for (int i = 0; i < nsel; i++) {
            int k = sel[i];

            if (i > 0)
                putchar(delim);
            if (k <= n)
                fputs(fields[k - 1], stdout);
        }
        putchar('\n');
    }

    if (fp != stdin)
        fclose(fp);
    return 0;
}
