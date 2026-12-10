/* Unit tests for split_fields(); run with `make test`. */
#include <stdio.h>
#include <string.h>

#include "split.h"

static int failures;

static void check(const char *input, char delim, int want_n, const char **want)
{
    char buf[256];
    char *fields[16];
    int n, i;

    strcpy(buf, input);
    n = split_fields(buf, delim, fields, 16);
    if (n != want_n) {
        printf("FAIL: split_fields(\"%s\") returned %d fields, want %d\n", input, n, want_n);
        failures++;
        return;
    }
    for (i = 0; i < n; i++) {
        if (strcmp(fields[i], want[i]) != 0) {
            printf("FAIL: split_fields(\"%s\") field %d is \"%s\", want \"%s\"\n", input, i + 1, fields[i], want[i]);
            failures++;
        }
    }
}

int main(void)
{
    const char *simple[] = { "alpha", "beta", "gamma" };
    const char *tabs[] = { "1", "two", "3" };
    const char *one[] = { "solo" };
    const char *empty_middle[] = { "a", "", "c" };

    check("alpha,beta,gamma", ',', 3, simple);
    check("1\ttwo\t3", '\t', 3, tabs);
    check("solo", ',', 1, one);
    check("a,,c", ',', 3, empty_middle);

    if (failures) {
        printf("%d test(s) failed\n", failures);
        return 1;
    }
    printf("test_split: all tests passed\n");
    return 0;
}
