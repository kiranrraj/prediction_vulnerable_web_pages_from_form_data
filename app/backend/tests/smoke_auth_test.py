# tests/smoke_auth_test.py
"""
Quick smoke test for the Vulnerability Scanner API auth endpoints.

Usage:
  python tests/smoke_auth_test.py --base-url http://127.0.0.1:8000 \
                                  --email testuser@example.com \
                                  --password "Secret123!" \
                                  --name "Test User"
If you omit email/password, a unique user will be generated automatically.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from typing import Any, Dict, Optional

import httpx


def pretty(obj: Any) -> str:
    try:
        return json.dumps(obj, indent=2, ensure_ascii=False)
    except Exception:
        return str(obj)


async def register(
    client: httpx.AsyncClient, base_url: str, email: str, password: str, name: str
) -> httpx.Response:
    payload = {"email": email, "password": password, "name": name}
    return await client.post(f"{base_url}/auth/register", json=payload)


async def login(
    client: httpx.AsyncClient, base_url: str, username: str, password: str
) -> httpx.Response:
    # OAuth2PasswordRequestForm uses x-www-form-urlencoded
    data = {"username": username, "password": password}
    headers = {"Content-Type": "application/x-www-form-urlencoded"}
    return await client.post(f"{base_url}/auth/token", data=data, headers=headers)


async def me(
    client: httpx.AsyncClient, base_url: str, token: Optional[str]
) -> httpx.Response:
    headers = {}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return await client.get(f"{base_url}/auth/me", headers=headers)


async def main() -> int:
    parser = argparse.ArgumentParser(description="Smoke-test the backend auth API")
    parser.add_argument(
        "--base-url", default="http://127.0.0.1:8000", help="FastAPI base URL"
    )
    parser.add_argument(
        "--email", default=None, help="User email (optional; if omitted, generated)"
    )
    parser.add_argument(
        "--password",
        default=None,
        help="User password (optional; if omitted, generated)",
    )
    parser.add_argument("--name", default="Smoke Test User", help="User name")
    parser.add_argument("--verbose", action="store_true", help="Print full responses")
    args = parser.parse_args()

    # Generate unique credentials if not provided
    ts = int(time.time())
    email = args.email or f"smoke{ts}@example.com"
    password = args.password or f"SmokePass{ts}!"
    name = args.name

    print(f"Base URL  : {args.base_url}")
    print(f"Email     : {email}")
    print(f"Password  : {password}")
    print(f"Name      : {name}")
    print("-" * 60)

    async with httpx.AsyncClient(timeout=10) as client:
        # 1) Register
        print("1) Registering new user...")
        r = await register(client, args.base_url, email, password, name)
        print(f"   Status: {r.status_code}")
        try:
            body = r.json()
        except Exception:
            body = r.text
        if args.verbose:
            print(pretty(body))

        if r.status_code not in (201, 409):  # 409 if email already exists
            print("❌ Unexpected status on register")
            return 1

        # 2) Duplicate register should 409
        print("2) Attempting duplicate registration (should be 409)...")
        r_dup = await register(client, args.base_url, email, password, name)
        print(f"   Status: {r_dup.status_code}")
        if args.verbose:
            try:
                print(pretty(r_dup.json()))
            except Exception:
                print(r_dup.text)
        if r_dup.status_code != 409:
            print(
                "⚠️ Expected 409 conflict on duplicate registration (check unique index)."
            )

        # 3) Login (get token)
        print("3) Logging in to obtain token...")
        r_login = await login(client, args.base_url, email, password)
        print(f"   Status: {r_login.status_code}")
        try:
            login_body = r_login.json()
        except Exception:
            login_body = {}
        if args.verbose:
            print(pretty(login_body))

        if r_login.status_code != 200 or "access_token" not in login_body:
            print("❌ Failed to obtain access token")
            return 1

        token = login_body["access_token"]
        print("   ✅ Got access token")

        # 4) /auth/me with token
        print("4) Calling /auth/me with valid token...")
        r_me = await me(client, args.base_url, token)
        print(f"   Status: {r_me.status_code}")
        try:
            me_body = r_me.json()
        except Exception:
            me_body = r_me.text
        if args.verbose:
            print(pretty(me_body))
        if r_me.status_code != 200:
            print("❌ /auth/me failed with valid token")
            return 1

        # Validate expected fields (handles either "_id" or "id")
        uid = me_body.get("_id") or me_body.get("id")
        if not uid or not me_body.get("email"):
            print("⚠️ /auth/me response missing expected fields")
        else:
            print(f"   ✅ Current user: {me_body.get('email')} (id={uid})")

        # 5) /auth/me with no token
        print("5) Calling /auth/me with NO token (should be 401)...")
        r_me_no = await me(client, args.base_url, None)
        print(f"   Status: {r_me_no.status_code}")
        if args.verbose:
            try:
                print(pretty(r_me_no.json()))
            except Exception:
                print(r_me_no.text)
        if r_me_no.status_code != 401:
            print("⚠️ Expected 401 when calling /auth/me without token.")

        # 6) /auth/me with a bad token
        print("6) Calling /auth/me with BAD token (should be 401)...")
        r_me_bad = await me(client, args.base_url, "bad.token.here")
        print(f"   Status: {r_me_bad.status_code}")
        if args.verbose:
            try:
                print(pretty(r_me_bad.json()))
            except Exception:
                print(r_me_bad.text)
        if r_me_bad.status_code != 401:
            print("⚠️ Expected 401 for bad token.")

    print("-" * 60)
    print("✅ Smoke test complete.")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(asyncio.run(main()))
    except KeyboardInterrupt:
        print("\nInterrupted.")
        sys.exit(130)
