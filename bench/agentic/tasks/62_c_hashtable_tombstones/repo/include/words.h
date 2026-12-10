#ifndef WCOUNT_WORDS_H
#define WCOUNT_WORDS_H

#include <stddef.h>

/*
 * next_word - find the next word in text[*pos..].
 *
 * A word is a maximal run of ASCII letters, digits and apostrophes. The word is lowercased and
 * NUL-terminated in place (the character after it is overwritten), *pos is moved past it and a
 * pointer to it is returned. Returns NULL when there are no more words.
 */
char *next_word(char *text, size_t len, size_t *pos);

#endif
