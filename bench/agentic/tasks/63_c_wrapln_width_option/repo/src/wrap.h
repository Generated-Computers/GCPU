#ifndef WRAPLN_WRAP_H
#define WRAPLN_WRAP_H

#include <stdio.h>

/*
 * wrap_stream - re-wrap the paragraphs read from `in` and write them to `out`.
 *
 * Paragraphs are separated by one or more blank lines (lines containing only whitespace). Inside a
 * paragraph, words (runs of non-whitespace) are joined with single spaces and filled greedily into
 * lines of at most `width` characters, each line starting with `prefix` (which counts towards the
 * width). A word that does not fit on a line by itself is put on its own line, unbroken. Paragraphs
 * are written separated by exactly one empty line.
 *
 * Returns 0 on success, -1 on a read/allocation error.
 */
int wrap_stream(FILE *in, FILE *out, int width, const char *prefix);

#endif
