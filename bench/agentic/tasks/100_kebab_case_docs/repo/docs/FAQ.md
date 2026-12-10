# FAQ

## Licensing

Acme Sync is licensed per seat, see [pricing changes](Release%20Notes%202024.md#pricing-changes).

## Why am I getting HTTP 429?

You are over the limit for your plan, see [rate limits](API%20Reference/Rate%20Limits.MD#limits-per-plan).

## What happens on a conflict?

The newer file wins and the older one is kept as `name (conflict).ext`; restore it with the
[CLI](How-To%20Guides/Using%20the%20CLI.md#restore) if needed. Back to the [top](#faq) or [home](index.md).

## How do I link to these pages from my own notes?

Use relative links, for example:

```markdown
See [Getting started](Getting%20Started.md) and [the FAQ](FAQ.md#licensing).
```
