# app\backend\scripts\create_initial_users.py
import asyncio
from motor.motor_asyncio import AsyncIOMotorClient
from passlib.context import CryptContext
from dotenv import load_dotenv
import os
import sys
from urllib.parse import quote_plus
from getpass import getpass  # For secure password input

# Load environment variables from .env file
load_dotenv()

# --- Configuration (Matches database.py and .env) ---
# NOTE: MONGO_URI MUST be URL-escaped in your .env file due to special characters in credentials
MONGO_URI = os.getenv("MONGO_URI")
DATABASE_NAME = os.getenv("DATABASE_NAME")

# Max password length for bcrypt is 72 bytes. We enforce this limit.
BCRYPT_MAX_LENGTH = 72

if not MONGO_URI or not DATABASE_NAME:
    print("FATAL: MONGO_URI or DATABASE_NAME not set in .env file.")
    sys.exit(1)

# --- Password Hashing Setup ---
# Must match the hashing scheme used in FastAPI's auth.py
pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")


def get_password_hash(password: str) -> str:
    """Hashes the plaintext password using bcrypt."""
    # TRUNCATE password to 72 bytes max to prevent 'password cannot be longer than 72 bytes' error
    if len(password.encode("utf-8")) > BCRYPT_MAX_LENGTH:
        # Note: We truncate the byte representation
        password = password.encode("utf-8")[:BCRYPT_MAX_LENGTH].decode(
            "utf-8", "ignore"
        )
        print(f"\n[WARNING] Password truncated to {BCRYPT_MAX_LENGTH} characters.")

    return pwd_context.hash(password)


def get_user_input():
    """Prompts the user for necessary credentials securely."""
    print("\n--- Enter New User Details ---")

    while True:
        email = input("Email: ").strip()
        if "@" in email and len(email) > 5:
            break
        print("Invalid email format. Please try again.")

    name = input("Full Name: ").strip()

    while True:
        # Use getpass() for secure, HIDDEN password input (cannot show asterisks easily/reliably)
        password = getpass(
            f"Password (min 6 chars, MAX {BCRYPT_MAX_LENGTH}, HIDDEN): "
        ).strip()
        if len(password) >= 6:
            break
        print("Password must be at least 6 characters long.")

    role = (
        input("Role (admin/standard, default=standard): ").strip().lower() or "standard"
    )
    if role not in ["admin", "standard"]:
        role = "standard"

    return {"email": email, "name": name, "password": password, "role": role}


async def create_user_interactive():
    client = None

    # Get user details from the command line
    user_data = get_user_input()

    print(
        f"\nAttempting to connect to MongoDB at: {MONGO_URI.split('@')[-1].split('/')[0]}..."
    )

    try:
        # 1. Connect to MongoDB, explicitly setting the authSource option
        # We parse the URI to manually pass the authSource parameter to the client constructor
        auth_source = (
            MONGO_URI.split("authSource=")[-1]
            if "authSource=" in MONGO_URI
            else "admin"
        )

        # Pass the authSource separately in the client constructor for robustness
        client = AsyncIOMotorClient(MONGO_URI, authSource=auth_source)
        db = client[DATABASE_NAME]
        users_collection = db["users"]

        email = user_data["email"]

        # 2. Check if user already exists
        existing_user = await users_collection.find_one({"email": email})
        if existing_user:
            print(f"\nSkipping user {email}: Already exists in the database.")
            return

        # 3. Hash the password
        hashed_password = get_password_hash(user_data["password"])

        # 4. Prepare the document for insertion
        user_doc = {
            "email": email,
            "name": user_data["name"],
            "role": user_data["role"],
            "hashed_password": hashed_password,
        }

        # 5. Insert the user
        await users_collection.insert_one(user_doc)

        print("\n" + "=" * 50)
        print(f"✅ SUCCESSFULLY CREATED NEW USER")
        print("=" * 50)
        print(f"   Email: {email}")
        print(f"   Name: {user_data['name']}")
        print(f"   Role: {user_data['role']}")
        print("=" * 50)

    except Exception as e:
        print(f"\n--- FATAL ERROR DURING DATABASE OPERATION ---")
        print(f"Error: {e}")
        print("\nTROUBLESHOOTING:")
        print("1. Ensure MongoDB is running and secured on port 27017.")
        print("2. Ensure your MONGO_URI in .env is URL-ESCAPED correctly.")
        print(
            f"3. Ensure the database user (vulnscanner_user) exists on the '{auth_source}' authSource."
        )

    finally:
        if client:
            client.close()


if __name__ == "__main__":
    asyncio.run(create_user_interactive())
