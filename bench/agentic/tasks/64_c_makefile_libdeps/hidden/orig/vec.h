#ifndef GEOM_VEC_H
#define GEOM_VEC_H

typedef struct {
    double x, y;
} vec2;

vec2 vec_add(vec2 a, vec2 b);
vec2 vec_sub(vec2 a, vec2 b);
vec2 vec_scale(vec2 a, double k);
double vec_cross(vec2 a, vec2 b);
double vec_len(vec2 a);

#endif
