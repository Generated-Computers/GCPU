#include <string.h>

#include "split.h"

int split_fields(char *line, char delim, char **fields, int max)
{
    char delims[2] = { delim, '\0' };
    int n = 0;
    char *tok = strtok(line, delims);

    while (tok != NULL) {
        if (n <= max)
            fields[n] = tok;
        n++;
        tok = strtok(NULL, delims);
    }
    return n;
}
