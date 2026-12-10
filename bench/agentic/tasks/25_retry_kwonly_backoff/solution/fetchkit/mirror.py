"""Mirror a set of URLs into a dict."""
import functools
import time

from .retry import with_retry


def mirror_all(urls, fetch, store, sleep=time.sleep):
    """Copy fetch(url) for every url into `store`. Returns the urls that failed."""
    failed = []
    for url in urls:
        try:
            store[url] = with_retry(functools.partial(fetch, url), 2, delay=0.05, exceptions=(IOError, ValueError), sleep=sleep)
        except (IOError, ValueError):
            failed.append(url)
    return failed
