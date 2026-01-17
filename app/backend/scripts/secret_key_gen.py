# app\backend\scripts\secret_key_gen.py
import os
import base64

# Generate 32 bytes
random_bytes = os.urandom(32)

# Encode to a URL-safe Base64 string
secret_key_base64 = base64.urlsafe_b64encode(random_bytes).decode("utf-8").rstrip("=")

print(secret_key_base64)
