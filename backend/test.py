import os
from dotenv import load_dotenv
from neo4j import GraphDatabase

# Force load the .env file
load_dotenv(override=True)

# Let's grab both possible username variables just in case
URI = os.getenv("NEO4J_URI")
USER = os.getenv("NEO4J_USER") or os.getenv("NEO4J_USERNAME") or "neo4j"
PASSWORD = os.getenv("NEO4J_PASSWORD")

print(f"Attempting connection to: {URI}")
print(f"Using Username: '{USER}'")
print(f"Password length: {len(PASSWORD) if PASSWORD else 0} characters")

try:
    driver = GraphDatabase.driver(URI, auth=(USER, PASSWORD))
    driver.verify_connectivity()
    print("✅ SUCCESS! The credentials are correct!")
except Exception as e:
    print(f"❌ FAILED: {e}")