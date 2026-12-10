"""Page-number pagination over an in-memory sequence."""


class InvalidPage(Exception):
    pass


class Paginator(object):
    def __init__(self, items, per_page, orphans=0, allow_empty_first_page=True):
        if per_page < 1:
            raise ValueError("per_page must be >= 1")
        if orphans < 0:
            raise ValueError("orphans must be >= 0")
        self.items = list(items)
        self.per_page = per_page
        self.orphans = orphans
        self.allow_empty_first_page = allow_empty_first_page

    @property
    def count(self):
        return len(self.items)

    @property
    def num_pages(self):
        """Total number of pages."""
        if self.count == 0 and not self.allow_empty_first_page:
            return 0
        hits = max(1, self.count - self.orphans)
        return -(-hits // self.per_page)

    @property
    def page_range(self):
        return range(1, self.num_pages + 1)

    def validate_number(self, number):
        if isinstance(number, float) and not number.is_integer():
            raise InvalidPage("page number %r is not an integer" % (number,))
        try:
            number = int(number)
        except (TypeError, ValueError):
            raise InvalidPage("page number %r is not an integer" % (number,))
        if number < 1:
            raise InvalidPage("page number %d is less than 1" % number)
        if number > self.num_pages:
            if number == 1 and self.allow_empty_first_page:
                return number
            raise InvalidPage("page %d contains no results" % number)
        return number

    def page(self, number):
        number = self.validate_number(number)
        bottom = (number - 1) * self.per_page
        top = bottom + self.per_page
        if top + self.orphans >= self.count:
            top = self.count
        return Page(self.items[bottom:top], number, self)

    def get_page(self, number):
        """Like page(), but invalid numbers give page 1 and numbers past the end give the last page."""
        try:
            number = self.validate_number(number)
        except InvalidPage:
            try:
                n = int(number)
            except (TypeError, ValueError):
                n = 1
            number = max(self.num_pages, 1) if n > 1 else 1
        return self.page(number)


class Page(object):
    def __init__(self, items, number, paginator):
        self.items = items
        self.number = number
        self.paginator = paginator

    def __repr__(self):
        return "<Page %d of %d>" % (self.number, self.paginator.num_pages)

    def __len__(self):
        return len(self.items)

    def __iter__(self):
        return iter(self.items)

    @property
    def has_next(self):
        return self.number < self.paginator.num_pages

    @property
    def has_previous(self):
        return self.number > 1

    @property
    def next_page_number(self):
        return self.paginator.validate_number(self.number + 1)

    @property
    def previous_page_number(self):
        return self.paginator.validate_number(self.number - 1)

    @property
    def start_index(self):
        """1-based position of the first item on this page (0 if the page is empty)."""
        if not self.items:
            return 0
        return (self.number - 1) * self.paginator.per_page + 1

    @property
    def end_index(self):
        """1-based position of the last item on this page (0 if the page is empty)."""
        if not self.items:
            return 0
        return self.start_index + len(self.items) - 1
