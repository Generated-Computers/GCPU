#include <ctype.h>

#include "words.h"

static int is_word_char(unsigned char c)
{
    return isalnum(c) || c == '\'';
}

char *next_word(char *text, size_t len, size_t *pos)
{
    size_t i = *pos;
    size_t start;

    while (i < len && !is_word_char((unsigned char)text[i]))
        i++;
    if (i >= len) {
        *pos = len;
        return NULL;
    }
    start = i;
    while (i < len && is_word_char((unsigned char)text[i])) {
        text[i] = (char)tolower((unsigned char)text[i]);
        i++;
    }
    /* text has one spare byte after len, so this is safe for a word at the very end */
    text[i] = '\0';
    *pos = i < len ? i + 1 : len;
    return text + start;
}
