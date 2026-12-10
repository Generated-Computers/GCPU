# account-audit

Monthly check that every employee has an account in the app and that the app has no accounts for people who left.

- `exports/hr.csv` – export from the HR system (Excel "CSV UTF-8", Windows line endings)
- `exports/app_users.txt` – `SELECT email FROM users` from the app database, pasted by hand
- `scripts/` – helper scripts
