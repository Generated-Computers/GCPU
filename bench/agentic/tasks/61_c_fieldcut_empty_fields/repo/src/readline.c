#include <stdio.h>
#include <string.h>

#include "readline.h"

#define LINE_MAX_LEN 256

char *read_line(FILE *fp)
{
    static char buf[LINE_MAX_LEN];
    size_t len;

    if (fgets(buf, sizeof buf, fp) == NULL)
        return NULL;
    len = strlen(buf);
    if (len > 0 && buf[len - 1] == '\n')
        buf[len - 1] = '\0';
    return buf;
}
