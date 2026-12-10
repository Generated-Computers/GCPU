#ifndef FIELDCUT_SPLIT_H
#define FIELDCUT_SPLIT_H

/*
 * split_fields - split one line into fields, in place.
 *
 *   line    the line to split, without its trailing newline. Every delimiter in it is overwritten
 *           with '\0' and fields[i] points into `line`.
 *   delim   the delimiter character (never '\0').
 *   fields  output array with room for `max` pointers.
 *   max     capacity of `fields`.
 *
 * Empty fields are preserved, including leading and trailing ones:
 *   "a,,c" -> "a", "", "c"      ",a," -> "", "a", ""      "" -> ""  (one empty field)
 *
 * At most `max` pointers are written to `fields`. The return value is the total number of fields
 * in the line, which may be larger than `max` (the extra fields are simply not stored).
 */
int split_fields(char *line, char delim, char **fields, int max);

#endif
