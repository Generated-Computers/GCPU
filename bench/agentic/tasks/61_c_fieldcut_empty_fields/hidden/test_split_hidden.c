/* hidden unit test for split_fields(): empty fields, return count, never more than max pointers */
#include <stdio.h>
#include <string.h>

#include "split.h"

#define SLOTS 24

static int failures;
static char SENTINEL[] = "SENTINEL";

static void expect(const char *input, char delim, int max, int want_n, const char **want)
{
    char buf[512];
    char *slots[SLOTS];
    int n, i, lim;
    size_t len = strlen(input);

    strcpy(buf, input);
    for (i = 0; i < SLOTS; i++)
        slots[i] = SENTINEL;
    n = split_fields(buf, delim, slots, max);
    if (n != want_n) {
        printf("FAIL: split_fields(\"%s\", max=%d) returned %d, want %d\n", input, max, n, want_n);
        failures++;
    }
    for (i = max; i < SLOTS; i++) {
        if (slots[i] != SENTINEL) {
            printf("FAIL: split_fields(\"%s\", max=%d) wrote fields[%d] (more than max pointers)\n", input, max, i);
            failures++;
            break;
        }
    }
    lim = want_n < max ? want_n : max;
    for (i = 0; i < lim; i++) {
        if (slots[i] == SENTINEL || slots[i] == NULL) {
            printf("FAIL: split_fields(\"%s\") did not store field %d\n", input, i + 1);
            failures++;
            continue;
        }
        if (slots[i] < buf || slots[i] > buf + len) {
            printf("FAIL: split_fields(\"%s\") field %d does not point into the line\n", input, i + 1);
            failures++;
            continue;
        }
        if (strcmp(slots[i], want[i]) != 0) {
            printf("FAIL: split_fields(\"%s\") field %d is \"%s\", want \"%s\"\n", input, i + 1, slots[i], want[i]);
            failures++;
        }
    }
}

int main(void)
{
    const char *abc[] = { "a", "b", "c" };
    const char *a_c[] = { "a", "", "c" };
    const char *lead[] = { "", "a", "" };
    const char *empty1[] = { "" };
    const char *three_empty[] = { "", "", "" };
    const char *word[] = { "abc" };
    const char *five[] = { "a", "b", "c", "d", "e" };
    const char *tabs[] = { "x", "", "y" };
    const char *trail[] = { "k", "v", "" };
    const char *many[] = { "1", "", "3", "", "", "6", "7", "", "9", "10", "", "12" };

    expect("a,b,c", ',', 8, 3, abc);
    expect("a,,c", ',', 8, 3, a_c);
    expect(",a,", ',', 8, 3, lead);
    expect("", ',', 8, 1, empty1);
    expect(",,", ',', 8, 3, three_empty);
    expect("abc", ',', 8, 1, word);
    expect("a,b,c,d,e", ',', 3, 5, five);
    expect("a,b,c,d,e", ',', 5, 5, five);
    expect("a,b,c,d,e", ',', 1, 5, five);
    expect("a,b,c", ',', 3, 3, abc);
    expect("x\t\ty", '\t', 8, 3, tabs);
    expect("k:v:", ':', 8, 3, trail);
    expect("1,,3,,,6,7,,9,10,,12", ',', 12, 12, many);
    expect("1,,3,,,6,7,,9,10,,12", ',', 4, 12, many);

    if (failures) {
        printf("%d check(s) failed\n", failures);
        return 1;
    }
    printf("hidden split tests passed\n");
    return 0;
}
