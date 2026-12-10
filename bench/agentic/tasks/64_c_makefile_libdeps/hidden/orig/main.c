/* geomcalc - read polygon vertices ("x,y" per line, '#' comments) and print some measurements. */
#include <stdio.h>
#include <string.h>

#include "geom/poly.h"
#include "geom/util.h"

int main(void)
{
    char line[512];
    poly p;
    int lineno = 0;
    vec2 c;

    poly_init(&p);
    while (fgets(line, sizeof line, stdin) != NULL) {
        char *s = trim(line);
        vec2 v;

        lineno++;
        if (*s == '\0' || *s == '#')
            continue;
        if (parse_pair(s, &v.x, &v.y) != 0) {
            fprintf(stderr, "geomcalc: line %d: expected two numbers\n", lineno);
            poly_free(&p);
            return 1;
        }
        if (poly_push(&p, v) != 0) {
            perror("geomcalc");
            return 1;
        }
    }
    c = poly_centroid(&p);
    printf("points %zu\n", p.n);
    printf("perimeter %.3f\n", poly_perimeter(&p));
    printf("area %.3f\n", poly_area(&p));
    printf("centroid %.3f %.3f\n", c.x, c.y);
    poly_free(&p);
    return 0;
}
