# accounts

Tiny user registry used by the forum prototype.

## Usernames

* The username is stored exactly as the user typed it, minus surrounding whitespace (the *display* name).
* Usernames are **unique regardless of case and Unicode representation**: two usernames are the same user if
  their canonical keys are equal, where

      canonical(name) = unicodedata.normalize("NFKC", name.strip()).casefold()

  So `Straße` and `STRASSE`, `john` and full-width `ｊｏｈｎ`, or `José` typed with a combining accent and with a
  precomposed `é` all name the same account.
* Every lookup by username (`Registry.get`, `Registry.remove`, `Registry.rename`, the CLI) goes through the
  canonical key.
* `search(registry, text)` returns the users whose canonical key contains `canonical(text)`, sorted by
  canonical key.

## Storage

`accounts.storage.save(registry, path)` / `load(path)` write and read a JSON file with the display names and
e-mails; the canonical index is rebuilt on load.

## CLI

```
python3 -m accounts --db users.json add NAME EMAIL
python3 -m accounts --db users.json show NAME
python3 -m accounts --db users.json search TEXT
```
