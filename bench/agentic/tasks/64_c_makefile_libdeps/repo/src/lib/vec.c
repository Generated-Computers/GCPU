#include <math.h>

#include "geom/vec.h"

vec2 vec_add(vec2 a, vec2 b)
{
    vec2 r = { a.x + b.x, a.y + b.y };
    return r;
}

vec2 vec_sub(vec2 a, vec2 b)
{
    vec2 r = { a.x - b.x, a.y - b.y };
    return r;
}

vec2 vec_scale(vec2 a, double k)
{
    vec2 r = { a.x * k, a.y * k };
    return r;
}

double vec_cross(vec2 a, vec2 b)
{
    return a.x * b.y - a.y * b.x;
}

double vec_len(vec2 a)
{
    return sqrt(a.x * a.x + a.y * a.y);
}
