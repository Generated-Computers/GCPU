"""A tiny triangle mesh container."""


class Mesh:
    def __init__(self, vertices=None, faces=None):
        self.vertices = list(vertices or [])
        self.faces = list(faces or [])

    def bounding_box(self):
        if not self.vertices:
            return None
        xs, ys, zs = zip(*self.vertices)
        return (min(xs), min(ys), min(zs)), (max(xs), max(ys), max(zs))

    def drop_unused_vertices(self):
        used = sorted({i for f in self.faces for i in f})
        remap = {old: new for new, old in enumerate(used)}
        self.vertices = [self.vertices[i] for i in used]
        self.faces = [tuple(remap[i] for i in f) for f in self.faces]
        return self
