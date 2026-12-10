"""JSON-file backed contact store."""
import json
import os

from .validate import email_key, valid_email


class StoreError(Exception):
    pass


class ContactStore(object):
    """Contacts kept in memory as a list of dicts {"name", "email", "phone"}; save() writes them back."""

    def __init__(self, path):
        self.path = path
        self.contacts = []
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                self.contacts = json.load(f)

    def has_email(self, email):
        key = email_key(email)
        return any(email_key(c["email"]) == key for c in self.contacts)

    def add(self, name, email, phone=""):
        name, email, phone = name.strip(), email.strip(), phone.strip()
        if not name:
            raise StoreError("name must not be empty")
        if not valid_email(email):
            raise StoreError("invalid email %r" % email)
        if self.has_email(email):
            raise StoreError("contact with email %s already exists" % email)
        contact = {"name": name, "email": email, "phone": phone}
        self.contacts.append(contact)
        return contact

    def find(self, text):
        text = text.lower()
        return [c for c in self.contacts if text in c["name"].lower() or text in c["email"].lower()]

    def save(self):
        tmp = self.path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(self.contacts, f, indent=2, ensure_ascii=False)
            f.write("\n")
        os.replace(tmp, self.path)
