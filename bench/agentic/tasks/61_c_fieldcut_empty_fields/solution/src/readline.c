#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "readline.h"

char *read_line(FILE *fp)
{
    static char *buf = NULL;
    static size_t cap = 0;
    ssize_t len = getline(&buf, &cap, fp);

    if (len < 0)
        return NULL;
    if (len > 0 && buf[len - 1] == '\n')
        buf[len - 1] = '\0';
    return buf;
}
