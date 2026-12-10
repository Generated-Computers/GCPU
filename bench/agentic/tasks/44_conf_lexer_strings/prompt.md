Our deploy script can't load the app config any more:

```
$ python3 deploy.py
Traceback (most recent call last):
  File "deploy.py", line 14, in <module>
    cfg = confl.load("examples/app.conf")
  File "/srv/tools/confl/__init__.py", line 14, in load
    return loads(f.read())
  File "/srv/tools/confl/__init__.py", line 9, in loads
    return Parser(Lexer(text).tokens()).parse()
  File "/srv/tools/confl/lexer.py", line 65, in tokens
    tok = self.next_token()
  File "/srv/tools/confl/lexer.py", line 86, in next_token
    return self.string(line, col)
  File "/srv/tools/confl/lexer.py", line 101, in string
    raise self.error("unterminated string", line, col)
confl.errors.ConfError: line 3, col 12: unterminated string
```

As far as I can tell `examples/app.conf` is valid according to the README. On top of that, the error positions are off: `python3 -m confl examples/broken.conf` says `line 8, col 9: expected '=' after key 'retries', got 3`, but the mistake is on line 12. Please fix confl so it handles everything the README describes and reports the right positions.
