
from dotenv import load_dotenv
load_dotenv()
import os
from groq import Groq
from services.query_planner import _classify_question

client = Groq(api_key=os.environ["GROQ_API_KEY"])
res = _classify_question(client, "llama3-70b-8192", "Let me know about mohammed salim detailly", [], "")
print(res)

