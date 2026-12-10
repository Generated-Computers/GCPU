#ifndef FIELDCUT_READLINE_H
#define FIELDCUT_READLINE_H

#include <stdio.h>

/*
 * read_line - read the next line from fp.
 *
 * Returns the line without its trailing newline, or NULL at end of input. A last line that is not
 * terminated by a newline is still returned. The returned buffer is owned by read_line and is only
 * valid until the next call; the caller may modify it in place.
 */
char *read_line(FILE *fp);

#endif
