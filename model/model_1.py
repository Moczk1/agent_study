from langchain_openai import ChatOpenAI


qwen3 = ChatOpenAI(model="qwen3-coder:30b",
                     base_url = "http://127.0.0.1:11434/v1",
                     api_key = "ollama",
                     temperature=0)

