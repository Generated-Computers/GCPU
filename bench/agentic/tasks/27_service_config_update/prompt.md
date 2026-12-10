We're rolling out pagerelay 1.8.0; please update the deployment config files:

1. `config/app.ini`: in `[server]` set `port = 8443` and `workers = 8` and add `tls = true`; in `[database]` set `pool_size = 20`; delete the whole `[legacy]` section; add a `[cache]` section with `backend = redis`, `url = redis://cache:6379/0` and `ttl_seconds = 300`.
2. `config/logging.json`: set the root logger's level to `WARNING` and add a logger `pagerelay.http` with level `DEBUG`, handlers `["console"]` and `propagate` false.
3. `deploy/compose.yml`: change the app image to `registry.example.com/pagerelay:1.8.0` and its published port from `8080:8080` to `8443:8443`, add `CACHE_URL=redis://cache:6379/0` to its environment list and `cache` to its `depends_on`, and add a new `cache` service with image `redis:7-alpine` and `restart: unless-stopped`.

Leave every other setting unchanged.
