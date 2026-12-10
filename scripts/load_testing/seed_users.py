# Creates dedicated synthetic accounts for scalability testing.

import os
from getpass import getpass

from sqlalchemy import select, text
from sqlalchemy.orm import Session

from evalarena.api.security import audit, passwords
from evalarena.database.models.auth import User
from scripts.load_testing.seed_database import (
    create_database_engine,
)
from scripts.load_testing.target import load_target

USER_COUNT = 100


def seed_users():
    engine = create_database_engine()

    password = os.getenv("LOAD_USER_PASSWORD") or getpass("Load test users password: ")

    if len(password) < 12:
        raise ValueError("Password must contain at least 12 characters")

    created = 0
    skipped = 0

    try:
        with Session(engine) as session, session.begin():
            # Confirm that we are using the isolated database.
            database = session.scalar(text("SELECT current_database()"))

            if database != load_target().database:
                raise RuntimeError("Unsafe database")

            for index in range(1, USER_COUNT + 1):
                email = f"loaduser{index:03d}@evalarena.test"

                existing_user = session.scalar(select(User).where(User.email == email))

                # Prevent duplicate accounts.
                if existing_user is not None:
                    skipped += 1
                    continue

                user = User(
                    email=email,
                    password_hash=passwords.hash(password),
                    role="engineer",
                    active=True,
                )

                session.add(user)
                session.flush()
                audit(session, "account.created", user.id)
                created += 1

                if created % 10 == 0:
                    print(f"Prepared {created} users...")

        print("\nUSER SEEDING COMPLETED")
        print(f"Created: {created}")
        print(f"Skipped: {skipped}")
        print(f"Total: {created + skipped}")

    finally:
        engine.dispose()


if __name__ == "__main__":
    seed_users()
