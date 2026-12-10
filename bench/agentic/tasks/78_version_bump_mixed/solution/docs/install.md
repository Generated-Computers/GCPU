# Installing meshtool

meshtool needs Python 3.8 or newer and libmeshio 1.8.2 or newer (installed automatically by pip).

Install the current release from PyPI:

```
pip install meshtool==1.9.0
```

or run it from the container image:

```
docker run --rm -v "$PWD:/data" meshtool info /data/model.obj
```
