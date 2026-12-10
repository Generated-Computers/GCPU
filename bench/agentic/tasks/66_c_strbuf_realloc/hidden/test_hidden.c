/* hidden strbuf/tmpl tests: run under UBSan with MALLOC_CHECK_=3 MALLOC_PERTURB_=165 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "strbuf.h"
#include "tmpl.h"

static int failures;
#define CHECK(cond)                                                                    \
    do {                                                                               \
        if (!(cond)) {                                                                 \
            fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, #cond);   \
            failures++;                                                                \
            if (failures > 20) exit(1);                                                \
        }                                                                              \
    } while (0)

static unsigned long long rng = 88172645463325252ULL;
static unsigned next_rand(void)
{
    rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
    return (unsigned)(rng >> 33);
}

static void invariants(const strbuf *sb)
{
    if (sb->cap == 0) {
        CHECK(sb->data == NULL && sb->len == 0);
    } else {
        CHECK(sb->len < sb->cap);
        CHECK(sb->data[sb->len] == '\0');
    }
}

#define REFMAX (8u << 20)
static char ref[REFMAX];
static char chunk[6000];

static void test_random_appends(void)
{
    strbuf sb;
    size_t rlen = 0;
    sb_init(&sb);
    for (int op = 0; op < 3000 && rlen < REFMAX - 20000; op++) {
        unsigned kind = next_rand() % 5;
        size_t n = next_rand() % (kind == 0 ? 5000 : 300);
        for (size_t i = 0; i < n; i++)
            chunk[i] = (char)('a' + next_rand() % 26);
        chunk[n] = '\0';
        int rc;
        if (kind == 0 || kind == 1) {
            rc = sb_appendn(&sb, chunk, n);
            memcpy(ref + rlen, chunk, n);
            rlen += n;
        } else if (kind == 2) {
            rc = sb_append(&sb, chunk);
            memcpy(ref + rlen, chunk, n);
            rlen += n;
        } else if (kind == 3) {
            rc = sb_putc(&sb, chunk[0] ? chunk[0] : 'q');
            ref[rlen++] = chunk[0] ? chunk[0] : 'q';
        } else {
            int k = (int)(next_rand() % 100000);
            rc = sb_appendf(&sb, "<%s:%d:%c>", chunk, k, 'Z');
            rlen += (size_t)sprintf(ref + rlen, "<%s:%d:%c>", chunk, k, 'Z');
        }
        CHECK(rc == 0);
        CHECK(sb.len == rlen);
        invariants(&sb);
        if (sb.len != rlen || memcmp(sb.data, ref, rlen) != 0) {
            fprintf(stderr, "contents differ after op %d (kind %u)\n", op, kind);
            failures++;
            break;
        }
    }
    sb_free(&sb);
    invariants(&sb);
}

static void test_appendf_growth(void)
{
    static char a[701], b[1501], expect[4000];
    memset(a, 'A', 700);
    memset(b, 'b', 1500);
    strbuf sb;
    sb_init(&sb);
    CHECK(sb_append(&sb, "x") == 0);
    CHECK(sb_appendf(&sb, "%s|%d|%s|%c|%.2f|%s", a, 12345, b, 'z', 3.14159, "end") == 0);
    snprintf(expect, sizeof expect, "x%s|%d|%s|%c|%.2f|%s", a, 12345, b, 'z', 3.14159, "end");
    CHECK(sb.len == strlen(expect));
    CHECK(sb.data && strcmp(sb.data, expect) == 0);
    invariants(&sb);
    sb_free(&sb);

    /* into an empty buffer */
    CHECK(sb_appendf(&sb, "%s-%s-%ld", b, a, 987654321L) == 0);
    snprintf(expect, sizeof expect, "%s-%s-%ld", b, a, 987654321L);
    CHECK(sb.data && strcmp(sb.data, expect) == 0);
    invariants(&sb);
    /* one that fits without growing */
    sb_free(&sb);
    CHECK(sb_reserve(&sb, 100) == 0);
    char *before = sb.data;
    CHECK(sb_appendf(&sb, "%d+%d=%s", 2, 2, "four") == 0);
    CHECK(sb.data == before);
    CHECK(strcmp(sb.data, "2+2=four") == 0);
    invariants(&sb);
    sb_free(&sb);
}

static void test_reserve_contract(void)
{
    strbuf sb;
    sb_init(&sb);
    CHECK(sb_append(&sb, "abc") == 0);
    CHECK(sb_reserve(&sb, 1000) == 0);
    CHECK(sb.cap >= sb.len + 1001);
    char *p = sb.data;
    static char k[1001];
    memset(k, 'k', 1000);
    CHECK(sb_append(&sb, k) == 0);
    CHECK(sb.data == p);
    CHECK(sb.len == 1003);
    invariants(&sb);
    for (int i = 0; i < 70000; i++)
        CHECK(sb_putc(&sb, (char)('0' + i % 10)) == 0);
    CHECK(sb.len == 71003);
    CHECK(sb.data[1003] == '0' && sb.data[71002] == '9');
    invariants(&sb);
    sb_free(&sb);
}

static void test_detach(void)
{
    strbuf sb;
    sb_init(&sb);
    char *e = sb_detach(&sb);
    CHECK(e && e[0] == '\0');
    free(e);
    for (int i = 0; i < 500; i++)
        CHECK(sb_append(&sb, "0123456789") == 0);
    char *s = sb_detach(&sb);
    CHECK(s && strlen(s) == 5000);
    invariants(&sb);
    CHECK(sb.cap == 0 && sb.len == 0 && sb.data == NULL);
    CHECK(sb_append(&sb, "again") == 0);
    CHECK(strcmp(sb.data, "again") == 0);
    free(s);
    sb_free(&sb);
}

static void test_tmpl_moves(void)
{
    const char *who = "the-quick-brown-fox-jumps-over-the-lazy-dog-again-and-again";
    struct tmpl_var vars[] = {{"who", who}, {"n", "7"}};
    char *bad = (char *)1;
    strbuf out;
    char expect[512];

    /* a value appended to an empty buffer */
    sb_init(&out);
    CHECK(tmpl_expand("{{who|upper}}!", vars, 2, &out, &bad) == 0);
    CHECK(bad == NULL);
    CHECK(out.data && strcmp(out.data, "THE-QUICK-BROWN-FOX-JUMPS-OVER-THE-LAZY-DOG-AGAIN-AND-AGAIN!") == 0);
    sb_free(&out);

    /* something allocated right after the buffer: growing it must move it */
    sb_init(&out);
    CHECK(sb_append(&out, "head:") == 0);
    void *blocker = malloc(64);
    CHECK(tmpl_expand("{{who|upper}} {{who|quote}} {{who|len}} {{n}} {{who|upper}}", vars, 2, &out, &bad) == 0);
    snprintf(expect, sizeof expect,
             "head:THE-QUICK-BROWN-FOX-JUMPS-OVER-THE-LAZY-DOG-AGAIN-AND-AGAIN \"%s\" 59 7 "
             "THE-QUICK-BROWN-FOX-JUMPS-OVER-THE-LAZY-DOG-AGAIN-AND-AGAIN", who);
    CHECK(out.data && strcmp(out.data, expect) == 0);
    if (out.data && strcmp(out.data, expect) != 0)
        fprintf(stderr, "got:  %s\nwant: %s\n", out.data, expect);
    invariants(&out);
    free(blocker);
    sb_free(&out);

    /* many upper-cased values, interleaved with other allocations */
    sb_init(&out);
    void *blockers[200];
    int ok = 1;
    for (int i = 0; i < 200; i++) {
        size_t before = out.len;
        CHECK(tmpl_expand("[{{who|upper}}]", vars, 2, &out, &bad) == 0);
        blockers[i] = malloc(16 + (size_t)i);
        if (out.len != before + 61 || memcmp(out.data + before + 1, "THE-QUICK", 9) != 0)
            ok = 0;
    }
    CHECK(ok);
    for (int i = 0; i < 200; i++)
        free(blockers[i]);
    sb_free(&out);

    /* errors */
    sb_init(&out);
    CHECK(tmpl_expand("a {{nope}} b", vars, 2, &out, &bad) == -1);
    CHECK(bad && strcmp(bad, "nope") == 0);
    free(bad);
    CHECK(tmpl_expand("{{who|lower}}", vars, 2, &out, &bad) == -1);
    CHECK(bad && strcmp(bad, "who|lower") == 0);
    free(bad);
    sb_free(&out);
}

int main(void)
{
    test_random_appends();
    test_appendf_growth();
    test_reserve_contract();
    test_detach();
    test_tmpl_moves();
    if (failures) {
        fprintf(stderr, "hidden strbuf/tmpl tests: %d failure(s)\n", failures);
        return 1;
    }
    printf("hidden strbuf/tmpl tests passed\n");
    return 0;
}
