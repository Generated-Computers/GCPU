#ifndef GEOM_UTIL_H
#define GEOM_UTIL_H

/* Removes leading and trailing whitespace in place and returns the start of the trimmed text. */
char *trim(char *s);

/* Parses two numbers separated by a comma and/or spaces, e.g. "1.5,2" or "3 -4".
   Returns 0 on success, -1 if s is not exactly two numbers. */
int parse_pair(const char *s, double *a, double *b);

#endif
