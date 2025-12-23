from src.loader import load_data
from src.rag import AdvancedRAG

rows = load_data("data/Jobs_Data.xlsx")
rag = AdvancedRAG(rows)

answer = rag.query(
    "Find remtoe prodct manager jobs with kubernets experience"
)

print(answer)


# import requests, os
# from dotenv import load_dotenv

# load_dotenv()

# API_URL = "https://router.huggingface.co/v1/chat/completions"
# headers = {"Authorization": f"Bearer {os.environ['HUGGINGFACE_API_KEY']}"}
# payload = {
#     "model": "openai/gpt-oss-120b:groq",
#     "messages": [{"role": "user", "content": "Hello world"}]
# }

# response = requests.post(API_URL, headers=headers, json=payload)

# print("Status code:", response.status_code)
# print("Raw response:", response.text)
