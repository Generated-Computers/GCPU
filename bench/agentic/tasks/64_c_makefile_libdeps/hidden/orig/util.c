#include <ctype.h>
#include <stdlib.h>
#include <string.h>

#include "geom/util.h"

char *trim(char *s)
{
    char *end;

    while (isspace((unsigned char)*s))
        s++;
    end = s + strlen(s);
    while (end > s && isspace((unsigned char)end[-1]))
        end--;
    *end = '\0';
    return s;
}

int parse_pair(const char *s, double *a, double *b)
{
    char *end;

    *a = strtod(s, &end);
    if (end == s)
        return -1;
    s = end;
    while (isspace((unsigned char)*s))
        s++;
    if (*s == ',')
        s++;
    *b = strtod(s, &end);
    if (end == s)
        return -1;
    while (isspace((unsigned char)*end))
        end++;
    return *end == '\0' ? 0 : -1;
}
