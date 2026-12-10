/* tmpl: expand {{name}} placeholders in template files.
 *
 *   tmpl [-D name=value]... [FILE]...
 *
 * Expands each FILE (or standard input when no FILE is given, or for "-") in order and writes the concatenated
 * result to standard output. Nothing is written when an error occurs. */
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "strbuf.h"
#include "tmpl.h"

static void usage(FILE *f)
{
    fprintf(f, "usage: tmpl [-D name=value]... [FILE]...\n");
}

static int read_all(FILE *f, strbuf *sb)
{
    char chunk[4096];
    size_t n;

    while ((n = fread(chunk, 1, sizeof chunk, f)) > 0)
        if (sb_appendn(sb, chunk, n) < 0)
            return -1;
    return ferror(f) ? -1 : 0;
}

int main(int argc, char **argv)
{
    struct tmpl_var *vars = NULL;
    size_t nvars = 0;
    int opt;

    while ((opt = getopt(argc, argv, "D:h")) != -1) {
        if (opt == 'D') {
            char *eq = strchr(optarg, '=');
            if (!eq || eq == optarg) {
                fprintf(stderr, "tmpl: bad definition '%s' (expected name=value)\n", optarg);
                return 2;
            }
            *eq = '\0';
            struct tmpl_var *nv = realloc(vars, (nvars + 1) * sizeof *vars);
            if (!nv) {
                perror("tmpl");
                return 1;
            }
            vars = nv;
            vars[nvars].name = optarg;
            vars[nvars].value = eq + 1;
            nvars++;
        } else if (opt == 'h') {
            usage(stdout);
            return 0;
        } else {
            usage(stderr);
            return 2;
        }
    }

    strbuf out, in;
    sb_init(&out);
    sb_init(&in);
    int status = 0;
    int nfiles = argc - optind;
    for (int i = 0; i < (nfiles ? nfiles : 1) && status == 0; i++) {
        const char *path = nfiles ? argv[optind + i] : "-";
        FILE *f = strcmp(path, "-") == 0 ? stdin : fopen(path, "r");
        if (!f) {
            fprintf(stderr, "tmpl: %s: %s\n", path, strerror(errno));
            status = 1;
            break;
        }
        int rc = read_all(f, &in);
        if (f != stdin)
            fclose(f);
        if (rc < 0) {
            fprintf(stderr, "tmpl: %s: read error\n", path);
            status = 1;
            break;
        }
        /* the output is usually about as long as the template */
        char *bad = NULL;
        if (sb_reserve(&out, in.len) < 0 || tmpl_expand(in.data ? in.data : "", vars, nvars, &out, &bad) < 0) {
            if (bad)
                fprintf(stderr, "tmpl: %s: undefined variable or filter in '{{%s}}'\n", path, bad);
            else
                fprintf(stderr, "tmpl: out of memory\n");
            free(bad);
            status = 1;
        }
        sb_free(&in);
    }
    if (status == 0)
        fwrite(out.data, 1, out.len, stdout);
    sb_free(&out);
    free(vars);
    return status;
}
