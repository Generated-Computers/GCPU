#include <string.h>

#include "split.h"

int split_fields(char *line, char delim, char **fields, int max)
{
    int n = 0;
    char *p = line;

    for (;;) {
        char *d = strchr(p, delim);

        if (n < max)
            fields[n] = p;
        n++;
        if (d == NULL)
            break;
        *d = '\0';
        p = d + 1;
    }
    return n;
}
