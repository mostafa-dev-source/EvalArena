# Provisions the first local administrator without accepting a password on the command line.

from argparse import ArgumentParser
from getpass import getpass

from pydantic import ValidationError
from sqlalchemy.exc import IntegrityError

from evalarena.api.routers.auth import Credentials
from evalarena.api.security import create_user


if __name__ == "__main__":
    parser = ArgumentParser(description="Create an EvalArena administrator")
    parser.add_argument("email")
    arguments = parser.parse_args()
    password = getpass("Administrator password ")
    if getpass("Confirm password ") != password:
        parser.exit(2, "Passwords do not match\n")
    try:
        credentials = Credentials(email=arguments.email, password=password)
        create_user(credentials.email, credentials.password.get_secret_value(), role="admin")
    except (IntegrityError, ValidationError):
        parser.exit(2, "Administrator could not be created\n")
    print("Administrator created")
    