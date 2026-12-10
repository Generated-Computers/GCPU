"""In-memory registry of users, indexed by canonical username."""
from .errors import DuplicateUser, UnknownUser
from .normalize import canonical, check_username


class User(object):
    def __init__(self, display, email):
        self.display = display
        self.email = email

    @property
    def key(self):
        return canonical(self.display)

    def __repr__(self):
        return "User(%r, %r)" % (self.display, self.email)


class Registry(object):
    def __init__(self):
        self._users = {}

    def __len__(self):
        return len(self._users)

    def __iter__(self):
        return iter(sorted(self._users.values(), key=lambda u: u.key))

    def __contains__(self, name):
        return canonical(name) in self._users

    def register(self, name, email):
        display = check_username(name)
        key = canonical(display)
        if key in self._users:
            raise DuplicateUser("username %r is taken (by %r)" % (display, self._users[key].display))
        user = User(display, email)
        self._users[key] = user
        return user

    def get(self, name):
        try:
            return self._users[canonical(name)]
        except KeyError:
            raise UnknownUser("no such user: %r" % name)

    def remove(self, name):
        user = self.get(name)
        del self._users[user.key]
        return user

    def rename(self, old, new):
        """Change a user's display name; the new name may differ from the old one only in case/representation."""
        user = self.get(old)
        display = check_username(new)
        key = canonical(display)
        if key != user.key and key in self._users:
            raise DuplicateUser("username %r is taken (by %r)" % (display, self._users[key].display))
        del self._users[user.key]
        user.display = display
        self._users[key] = user
        return user
